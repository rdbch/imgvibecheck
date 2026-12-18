"""JAX backend contract (CPU, GPU, TPU): input conversion, blur, padding, Sobel and quantization helpers."""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

NAME = "jax"
_ACCELERATORS = ("gpu", "cuda", "rocm", "tpu")


def has_accelerator() -> bool:
    return jax.default_backend() in _ACCELERATORS


def is_native(x) -> bool:
    return isinstance(x, jax.Array)


def to_numpy(x) -> np.ndarray:
    return np.asarray(x)


def finalize(out, original):
    """A float32 jax array (0-d for a single image)."""
    return out.astype(jnp.float32)


# ------------------------------------------------------------------ gray conversion
def normalize(x: jax.Array) -> jax.Array:
    """uint8 stays; everything else becomes float32 in [0, 1] (integers are divided by their max)."""
    if x.dtype == jnp.uint8:
        return x
    if x.dtype == jnp.bool_:
        return x.astype(jnp.float32)
    if jnp.issubdtype(x.dtype, jnp.integer):
        return x.astype(jnp.float32) / jnp.iinfo(x.dtype).max
    return x.astype(jnp.float32)


def rgb_to_gray_uint8(r: jax.Array, g: jax.Array, b: jax.Array) -> jax.Array:
    """Fixed-point ITU-R 601, the same formula as PIL's "L" conversion, so results are bit-identical."""
    r, g, b = r.astype(jnp.int32), g.astype(jnp.int32), b.astype(jnp.int32)
    return ((r * 19595 + g * 38470 + b * 7471 + 0x8000) >> 16).astype(jnp.uint8)


def as_array(x, device) -> jax.Array:
    """A jax array on ``device``; by default a jax array stays where it is and an array goes to the default device.

    float64 and 64-bit integer arrays are converted on the host (JAX is 32-bit unless x64 is enabled).
    """
    if not isinstance(x, jax.Array):
        a = np.asarray(x)
        if a.dtype == np.float64:
            a = a.astype(np.float32)
        elif a.dtype.kind in "ui" and a.dtype.itemsize == 8:
            a = (a / np.float32(np.iinfo(a.dtype).max)).astype(np.float32)
        x = a
    return jax.device_put(x, device) if device is not None else jnp.asarray(x)


def prepare(x, layout, device) -> jax.Array:
    """Any supported layout -> (N, H, W) uint8 or float32 in [0, 1], on ``device`` (a jax device or platform name)."""
    if isinstance(device, str):
        device = jax.devices(device)[0]
    x = _to_gray(as_array(x, device), layout)
    if x.ndim == 4:  # float colour, (N, C, H, W)
        x = _float_gray_jit(x)
    return x


def _float_gray(f: jax.Array) -> jax.Array:
    return 0.299 * f[:, 0] + 0.587 * f[:, 1] + 0.114 * f[:, 2]


_float_gray_jit = jax.jit(_float_gray)


# one compiled call instead of ~10 eager dispatches; the layout (hashable) picks the code path at trace time.
# Float colour comes back as normalized (N, C, H, W) for the weighted sum in ``prepare``.
@partial(jax.jit, static_argnames=("layout",))
def _to_gray(x: jax.Array, layout) -> jax.Array:
    ch = layout.channel_axis
    if not layout.batched:
        x = x[None]
        ch = None if ch is None else ch + 1
    if ch is not None:
        x = jnp.moveaxis(x, ch, 1)
        if x.shape[1] == 1:
            x = x[:, 0]
        elif x.dtype == jnp.uint8:
            x = rgb_to_gray_uint8(x[:, 0], x[:, 1], x[:, 2])
    return normalize(x)


# ------------------------------------------------------------------ spatial helpers
def pad_reflect(x: jax.Array, pad: tuple[int, int, int, int]) -> jax.Array:
    """Reflect-pad the last two axes by (top, bottom, left, right)."""
    top, bottom, left, right = pad
    if not any(pad):
        return x
    return jnp.pad(x, ((0, 0), (top, bottom), (left, right)), mode="reflect")


def sobel(x: jax.Array, scale: float | None = 0.25) -> tuple[jax.Array, jax.Array]:
    """Sobel gradients; the default scale makes a unit step edge give 1.

    With ``scale=None`` integer inputs give exact integer gradients.
    """
    p = pad_reflect(x, (1, 1, 1, 1))
    # separable: [1, 2, 1] smoothing across the derivative direction, then a central difference
    sy = p[:, :-2] + 2 * p[:, 1:-1] + p[:, 2:]
    sx = p[:, :, :-2] + 2 * p[:, :, 1:-1] + p[:, :, 2:]
    gx, gy = sy[:, :, 2:] - sy[:, :, :-2], sx[:, 2:] - sx[:, :-2]
    return (gx, gy) if scale is None else (gx * scale, gy * scale)


def round_uint8(x: jax.Array) -> jax.Array:
    return jnp.clip(jnp.round(x), 0, 255).astype(jnp.uint8)


def gaussian_blur(x: jax.Array, sigma: float, ksize: int) -> jax.Array:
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


def blur(gray: jax.Array, sigma: float, ksize: int) -> jax.Array:
    """Gaussian pre-blur; uint8 images are blurred in float and rounded back to uint8 (like OpenCV)."""
    if ksize == 1:
        return gray
    # one compiled call instead of ~4 * ksize eager dispatches (on CPU, XLA fuses multiply-adds, so the
    # last bit can differ from the eager result and a blurred uint8 pixel can round to its neighbour)
    return _blur_jit(gray, sigma, ksize)


def _blur(gray: jax.Array, sigma: float, ksize: int) -> jax.Array:
    if gray.dtype == jnp.uint8:
        return round_uint8(gaussian_blur(gray.astype(jnp.float32), sigma, ksize))
    return gaussian_blur(gray, sigma, ksize)


_blur_jit = jax.jit(_blur, static_argnames=("sigma", "ksize"))


# ------------------------------------------------------------------ quantization
def quantize(x: jax.Array, bins: int, lo: float, hi: float) -> jax.Array:
    """floor((x - lo) / (hi - lo) * bins) clipped to [0, bins - 1], int32."""
    return jnp.clip((x - lo) * (bins / (hi - lo)), 0, bins - 1).astype(jnp.int32)


def quantize_int(x: jax.Array, bins: int, lo: int, hi: int) -> jax.Array:
    """Exact integer version of :func:`quantize` for integer inputs."""
    return jnp.clip((x.astype(jnp.int32) - lo) * bins // (hi - lo), 0, bins - 1)
