"""NumPy backend contract: input conversion, blur, padding, Sobel and quantization helpers."""

from __future__ import annotations

import numpy as np

NAME = "numpy"


def has_accelerator() -> bool:
    return False


def is_native(x) -> bool:
    return isinstance(x, np.ndarray)


def to_numpy(x) -> np.ndarray:
    return np.asarray(x)


def finalize(out, original):
    """A Python float for a 0-d result, the array otherwise."""
    o = np.asarray(out)
    return float(o) if o.ndim == 0 else o


# ------------------------------------------------------------------ gray conversion
def normalize(x: np.ndarray) -> np.ndarray:
    """uint8 stays; everything else becomes float32 in [0, 1] (integers are divided by their max)."""
    if x.dtype == np.uint8:
        return x
    if x.dtype == np.bool_:
        return x.astype(np.float32)
    if np.issubdtype(x.dtype, np.integer):
        return (x / np.float32(np.iinfo(x.dtype).max)).astype(np.float32, copy=False)
    return x.astype(np.float32, copy=False)


def rgb_to_gray_uint8(r, g, b):
    """Fixed-point ITU-R 601, the same formula as PIL's "L" conversion, so results are bit-identical."""
    y = r.astype(np.int32) * 19595
    y += g.astype(np.int32) * 38470
    y += b.astype(np.int32) * 7471
    y += 0x8000
    y >>= 16
    return y.astype(np.uint8)


def pil_rgb_to_gray(x: np.ndarray) -> np.ndarray:
    """(N, H, W, 3|4) uint8 -> (N, H, W) via PIL's C converter (~4x faster, same formula)."""
    from PIL import Image

    out = np.empty(x.shape[:3], dtype=np.uint8)
    for i, im in enumerate(x):
        out[i] = np.asarray(Image.fromarray(np.ascontiguousarray(im)).convert("L"))
    return out


def prepare(x, layout, device) -> np.ndarray:
    """Any supported layout -> (N, H, W) uint8 or float32 in [0, 1]."""
    x = np.asarray(x)
    ch = layout.channel_axis
    if not layout.batched:
        x = x[None]
        ch = None if ch is None else ch + 1
    if ch is not None and x.dtype == np.uint8 and ch == x.ndim - 1 and x.shape[-1] in (3, 4):
        x = pil_rgb_to_gray(x)
    elif ch is not None:
        x = np.moveaxis(x, ch, 1)
        if x.shape[1] == 1:
            x = x[:, 0]
        elif x.dtype == np.uint8:
            x = rgb_to_gray_uint8(x[:, 0], x[:, 1], x[:, 2])
        else:
            f = normalize(x)
            x = 0.299 * f[:, 0] + 0.587 * f[:, 1] + 0.114 * f[:, 2]
    return normalize(x)


# ------------------------------------------------------------------ spatial helpers
def pad_reflect(x: np.ndarray, pad: tuple[int, int, int, int]) -> np.ndarray:
    """Reflect-pad the last two axes by (top, bottom, left, right)."""
    top, bottom, left, right = pad
    if not any(pad):
        return x
    return np.pad(x, ((0, 0), (top, bottom), (left, right)), mode="reflect")


def sobel(x: np.ndarray, scale: float | None = 0.25) -> tuple[np.ndarray, np.ndarray]:
    """Sobel gradients; the default scale makes a unit step edge give 1.

    With ``scale=None`` integer inputs give exact integer gradients.
    """
    p = pad_reflect(x, (1, 1, 1, 1))
    # separable: [1, 2, 1] smoothing across the derivative direction, then a central difference
    sy = p[:, :-2] + 2 * p[:, 1:-1] + p[:, 2:]
    sx = p[:, :, :-2] + 2 * p[:, :, 1:-1] + p[:, :, 2:]
    gx, gy = sy[:, :, 2:] - sy[:, :, :-2], sx[:, 2:] - sx[:, :-2]
    return (gx, gy) if scale is None else (gx * scale, gy * scale)


def round_uint8(x: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def gaussian_blur(x: np.ndarray, sigma: float, ksize: int) -> np.ndarray:
    """Separable Gaussian blur of a float batch; reflect borders (OpenCV's BORDER_REFLECT_101)."""
    r = ksize // 2
    t = np.arange(ksize) - r
    w = np.exp(-(t**2) / (2.0 * sigma**2))
    w = (w / w.sum()).tolist()
    h, wd = x.shape[-2:]
    p = pad_reflect(x, (r, r, 0, 0))
    y = sum(w[i] * p[:, i : i + h] for i in range(ksize))
    p = pad_reflect(y, (0, 0, r, r))
    return sum(w[i] * p[:, :, i : i + wd] for i in range(ksize))


def blur(gray: np.ndarray, sigma: float, ksize: int) -> np.ndarray:
    """Gaussian pre-blur; uint8 images are blurred in float and rounded back to uint8 (like OpenCV)."""
    if ksize == 1:
        return gray
    if gray.dtype == np.uint8:
        return round_uint8(gaussian_blur(gray.astype(np.float32, copy=False), sigma, ksize))
    return gaussian_blur(gray, sigma, ksize)


# ------------------------------------------------------------------ quantization
def quantize(x: np.ndarray, bins: int, lo: float, hi: float) -> np.ndarray:
    """floor((x - lo) / (hi - lo) * bins) clipped to [0, bins - 1], int32."""
    q = (x - lo) * (bins / (hi - lo))
    np.clip(q, 0, bins - 1, out=q)
    return q.astype(np.int32)


def quantize_int(x: np.ndarray, bins: int, lo: int, hi: int) -> np.ndarray:
    """Exact integer version of :func:`quantize` for integer inputs."""
    q = (x.astype(np.int32) - lo) * bins // (hi - lo)
    return np.clip(q, 0, bins - 1, out=q)
