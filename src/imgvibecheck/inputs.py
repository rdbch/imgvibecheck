"""Input handling: layout inference, PIL/array normalization and conversion back to the caller's framework."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import numpy as np

CHANNEL_SIZES = (1, 3, 4)


@dataclass(frozen=True)
class Layout:
    """How an input array maps onto (N, H, W)."""

    batched: bool
    channel_axis: int | None  # axis in the *original* array, None for grayscale


def infer_layout(shape: tuple[int, ...]) -> Layout:
    """Infer the image layout from an array shape.

    - ``(H, W)``                      single grayscale image
    - ``(H, W, C)`` / ``(C, H, W)``   single color image, C in {1, 3, 4}
    - ``(N, H, W)``                   batch of grayscale images
    - ``(N, C, H, W)`` / ``(N, H, W, C)``  batch of color images

    Channels-last wins ties for 3D inputs; a grayscale batch with N in {1, 3, 4}
    is ambiguous, so pass it as ``(N, 1, H, W)``.
    """
    nd = len(shape)
    if nd == 2:
        return Layout(False, None)
    if nd == 3:
        if shape[-1] in CHANNEL_SIZES:
            return Layout(False, 2)
        if shape[0] in CHANNEL_SIZES:
            return Layout(False, 0)
        return Layout(True, None)
    if nd == 4:
        if shape[1] in CHANNEL_SIZES:
            return Layout(True, 1)
        if shape[-1] in CHANNEL_SIZES:
            return Layout(True, 3)
    raise ValueError(
        f"unsupported image shape {tuple(shape)}; expected (H, W), (H, W, C), (C, H, W), "
        "(N, H, W), (N, C, H, W) or (N, H, W, C) with C in {1, 3, 4}"
    )


def array_kind(x: Any) -> str:
    """'torch', 'jax' or 'numpy' (anything else), detected without importing frameworks."""
    module = type(x).__module__
    if module.startswith("torch"):
        return "torch"
    if module.startswith(("jax", "jaxlib")):
        return "jax"
    return "numpy"


def _is_pil(x: Any) -> bool:
    return type(x).__module__.startswith("PIL.")


def pil_to_numpy(img) -> np.ndarray:
    """PIL image -> uint8 grayscale (or uint16/float for high bit-depth modes)."""
    mode = img.mode
    if mode in ("L", "I;16", "I;16L", "I;16B", "F"):
        return np.asarray(img)
    if mode == "I":
        a = np.asarray(img)
        return np.clip(a, 0, 65535).astype(np.uint16)
    # C fixed-point conversion, identical to the backends' uint8 RGB -> gray formula
    return np.asarray(img.convert("L"))


def prepare_input(image: Any) -> tuple[Any, str]:
    """Return ``(array, kind)`` where kind is 'numpy', 'torch' or 'jax'."""
    if isinstance(image, (str, bytes, os.PathLike)):
        raise TypeError(
            "imgvibecheck does not load files; pass a PIL image or an array, e.g. "
            "ivc.entropy(PIL.Image.open(path)) or ivc.entropy(np.asarray(...))"
        )
    if _is_pil(image):
        return pil_to_numpy(image), "numpy"
    kind = array_kind(image)
    if kind == "numpy":
        image = np.asarray(image)
        if image.dtype == object or image.ndim < 2:
            raise TypeError(f"cannot interpret {type(image).__name__} of shape {image.shape} as an image")
    return image, kind


def foreign_to_numpy(x: Any, kind: str) -> np.ndarray:
    """Convert a torch tensor or jax array to a NumPy array."""
    if kind == "torch":
        import torch

        x = x.detach()
        if x.dtype.is_floating_point and x.dtype not in (torch.float16, torch.float32, torch.float64):
            x = x.float()  # bfloat16 / float8 have no numpy equivalent
        return x.cpu().numpy()
    return np.asarray(x)


def from_numpy(out: np.ndarray, kind: str, original: Any):
    """Return a NumPy result in the framework (and on the device) of the input."""
    if kind == "numpy":
        return float(out) if out.ndim == 0 else out
    if kind == "torch":
        import torch

        t = torch.from_numpy(np.array(out, copy=True))
        return t.to(device=original.device, dtype=torch.float32)
    import jax
    import jax.numpy as jnp

    device = next(iter(original.devices()))
    return jax.device_put(jnp.asarray(out, dtype=jnp.float32), device)
