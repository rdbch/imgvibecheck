"""Reusable per-metric classes: parameters, blur and backend are validated once."""

from __future__ import annotations

from typing import Any

from .. import backends, registry
from . import scores
from ._run import run
from ._validate import check_bins, check_map_args, check_threshold, resolve_blur


class _Metric:
    """Shared behaviour of the metric classes; subclasses set ``name``, ``description`` and ``_check``."""

    name: str
    description: str
    histogram = True  # does the metric have a windowed-histogram ``method``?

    def __init__(self, params: dict[str, Any], blur, blur_ksize, backend: str, device: Any):
        self._check(params)
        self.params = params
        self.blur = resolve_blur(blur, blur_ksize)
        self.backend = backend
        self.device = device
        if backend != "auto":
            backends.load(backend)  # unknown name -> ValueError, missing framework -> ImportError
            registry.get_impl(self.name, backend)

    @staticmethod
    def _check(params: dict[str, Any]) -> None:
        raise NotImplementedError

    def _merged(self, overrides: dict[str, Any]) -> dict[str, Any]:
        unknown = sorted(set(overrides) - set(self.params))
        if unknown:
            raise TypeError(f"{self.name} got unexpected parameter(s) {unknown}; valid: {sorted(self.params)}")
        params = {**self.params, **overrides}
        if overrides:
            self._check(params)
        return params

    def __call__(self, image: Any, **overrides):
        """Global score; ``overrides`` replace metric parameters for this call only."""
        return run(image, self.name, self._merged(overrides), backend=self.backend, device=self.device, blur=self.blur)

    def get_map(
        self,
        image: Any,
        *,
        kernel_size: int = 32,
        stride: int | None = None,
        padding: str = "valid",
        method: str = "auto",
        **overrides,
    ):
        """Sliding-window map, see :mod:`imgvibecheck.maps`."""
        return self._map(image, kernel_size, stride, padding, method, overrides)

    def _map(self, image, kernel_size, stride, padding, method, overrides):
        stride = check_map_args(kernel_size, stride, padding, method, self.histogram)
        return run(
            image,
            self.name,
            self._merged(overrides),
            backend=self.backend,
            device=self.device,
            blur=self.blur,
            map_args=(kernel_size, stride, padding, method),
        )

    def __repr__(self) -> str:
        params = ", ".join(f"{k}={v!r}" for k, v in self.params.items())
        blur = "" if self.blur is None else f", blur={self.blur[0]}, blur_ksize={self.blur[1]}"
        return f"{type(self).__name__}({params}{blur}, backend={self.backend!r})"


class Entropy(_Metric):
    name = "entropy"
    description = "Shannon entropy of grayscale pixel intensities (bits)"

    def __init__(self, *, bins=256, normalize=False, blur=None, blur_ksize=None, backend="auto", device=None):
        super().__init__({"bins": bins, "normalize": normalize}, blur, blur_ksize, backend, device)

    @staticmethod
    def _check(params):
        check_bins(params["bins"], 65536, "entropy supports at most 65536 bins")


class Delentropy(_Metric):
    name = "delentropy"
    description = "Larkin's delentropy: entropy of the joint Sobel gradient histogram (bits)"

    def __init__(self, *, bins=2041, normalize=False, blur=None, blur_ksize=None, backend="auto", device=None):
        super().__init__({"bins": bins, "normalize": normalize}, blur, blur_ksize, backend, device)

    @staticmethod
    def _check(params):
        check_bins(params["bins"], 2048, "delentropy supports at most 2048 bins per axis")


class _WindowMeanMetric(_Metric):
    """Metrics built from per-pixel features and window means: no histogram, so no ``method``."""

    histogram = False

    def get_map(
        self,
        image: Any,
        *,
        kernel_size: int = 32,
        stride: int | None = None,
        padding: str = "valid",
        **overrides,
    ):
        """Sliding-window map, see :mod:`imgvibecheck.maps` (no ``method``: there is no histogram)."""
        return self._map(image, kernel_size, stride, padding, None, overrides)


class EdgeDensity(_WindowMeanMetric):
    name = "edge_density"
    description = "Fraction of Sobel edge pixels (or mean gradient magnitude)"

    def __init__(self, *, threshold=0.1, normalize=False, blur=None, blur_ksize=None, backend="auto", device=None):
        super().__init__({"threshold": threshold, "normalize": normalize}, blur, blur_ksize, backend, device)

    @staticmethod
    def _check(params):
        check_threshold(params["threshold"])


class Laplacian(_WindowMeanMetric):
    name = "laplacian"
    description = "Variance of the 4-neighbour Laplacian (sharpness / fine detail)"

    def __init__(self, *, normalize=False, blur=None, blur_ksize=None, backend="auto", device=None):
        super().__init__({"normalize": normalize}, blur, blur_ksize, backend, device)

    @staticmethod
    def _check(params):
        pass


CLASSES = {"entropy": Entropy, "edge_density": EdgeDensity, "delentropy": Delentropy, "laplacian": Laplacian}
SCORE_FUNCTIONS = {
    scores.entropy: Entropy,
    scores.edge_density: EdgeDensity,
    scores.delentropy: Delentropy,
    scores.laplacian: Laplacian,
}
