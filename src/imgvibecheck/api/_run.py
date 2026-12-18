"""The single code path behind every score and map function."""

from __future__ import annotations

from typing import Any

from .. import backends, registry
from ..inputs import foreign_to_numpy, from_numpy, infer_layout, prepare_input
from ..utils import map_geometry


def run(image: Any, metric: str, params: dict[str, Any], *, backend: str, device: Any, blur, map_args=None):
    """Compute ``metric`` on ``image``.

    ``blur`` is ``(sigma, ksize)`` or None; ``map_args`` is ``(kernel_size, stride, padding, method)``
    for maps and None for global scores (``method`` is None for metrics that are not histograms).
    """
    arr, kind = prepare_input(image)
    layout = infer_layout(tuple(arr.shape))
    name = backends.resolve(backend, kind)
    module = backends.load(name)
    impl = registry.get_impl(metric, name)

    if kind != name and kind != "numpy":
        arr = foreign_to_numpy(arr, kind)
    gray = module.prepare(arr, layout, device)

    if blur is not None:
        sigma, ksize = blur
        h, w = gray.shape[-2:]
        if min(h, w) <= ksize // 2:
            raise ValueError(f"blur_ksize={ksize} is too large for a {h}x{w} image")
        gray = module.blur(gray, sigma, ksize)

    if map_args is None:
        out = impl.score(gray, **params)
    else:
        kernel_size, stride, padding, method = map_args
        h, w = gray.shape[-2:]
        geom = map_geometry(h, w, kernel_size, stride, padding)
        extra = {"method": method} if impl.histogram else {}
        out = impl.get_map(gray, **params, kernel_size=kernel_size, stride=stride, geom=geom, **extra)

    if not layout.batched:
        out = out[0]
    if kind == name:
        return module.finalize(out, arr)
    return from_numpy(module.to_numpy(out), kind, image)
