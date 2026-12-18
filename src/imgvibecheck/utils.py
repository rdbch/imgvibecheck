"""Shared helpers: window geometry, the cost model that picks the map method, and entropy lookup tables."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

PADDINGS = ("valid", "same")
MAP_METHODS = ("auto", "bincount", "sort", "boxfilter", "slide")

# max number of elements a single chunk of a windowed kernel may materialize
CHUNK_ELEMENTS = 1 << 23
# max histogram entries the "slide" map method keeps for all its bands at once
SLIDE_MAX_ENTRIES = 1 << 23


def default_stride(kernel_size: int, stride: int | None) -> int:
    return max(1, kernel_size // 2) if stride is None else stride


@dataclass(frozen=True)
class MapGeometry:
    pad: tuple[int, int, int, int]  # top, bottom, left, right
    out_h: int
    out_w: int


def map_geometry(h: int, w: int, kernel_size: int, stride: int, padding: str) -> MapGeometry:
    if kernel_size < 1 or stride < 1:
        raise ValueError("kernel_size and stride must be >= 1")
    if padding not in PADDINGS:
        raise ValueError(f"padding must be one of {PADDINGS}, got {padding!r}")
    if kernel_size > min(h, w):
        raise ValueError(f"kernel_size={kernel_size} is larger than the image ({h}x{w})")
    k = kernel_size
    if padding == "valid":
        return MapGeometry((0, 0, 0, 0), (h - k) // stride + 1, (w - k) // stride + 1)
    before, after = (k - 1) // 2, k // 2
    return MapGeometry((before, after, before, after), (h - 1) // stride + 1, (w - 1) // stride + 1)


def reflect_index(n: int, before: int, after: int) -> np.ndarray:
    """Indices implementing numpy-style 'reflect' padding along an axis of length n."""
    i = np.arange(-before, n + after)
    if n == 1:
        return np.zeros_like(i)
    period = 2 * (n - 1)
    i = np.abs(i) % period
    return np.where(i >= n, period - i, i)


@lru_cache(maxsize=64)
def xlogx_table(n: int) -> np.ndarray:
    """``t[c] = c * log2(c)`` for c in [0, n], with t[0] = 0."""
    c = np.arange(n + 1, dtype=np.float64)
    t = np.zeros(n + 1)
    t[1:] = c[1:] * np.log2(c[1:])
    return t


@lru_cache(maxsize=64)
def xlogx_diff_table(n: int) -> np.ndarray:
    """``d[r] = t[r] - t[r-1]`` so that summing d over ranks 1..c gives c*log2(c)."""
    t = xlogx_table(n)
    d = np.zeros(n + 1)
    d[1:] = np.diff(t)
    return d


@dataclass(frozen=True)
class SlideCosts:
    """Coefficients of the "slide" method (~ns): per-pixel and per-bin cost of a band's full count,
    per-window update cost, and the call overhead of ``calls_per_step`` calls per update step."""

    start_px: float
    start_bin: float
    update: float
    call_ns: float
    calls_per_step: int


# Coefficients of the NumPy "slide" kernel (fitted on an Apple M-series CPU). Torch on MPS runs this same host
# kernel; the native torch/JAX CPU kernels are not part of "auto" and have no coefficients.
NUMPY_SLIDE = SlideCosts(2.1, 1.25, 2.5, 500, 8)


@dataclass(frozen=True)
class MapCosts:
    """Per-backend cost coefficients (~ns per element) of the windowed-entropy methods.

    With nwin windows of kk pixels (M = nwin * kk), B bins and an Hp x Wp image:

    - bincount:  M * bincount_px + nwin * B * bincount_bin
    - sort:      M * log2(kk) * sort_px
    - boxfilter: per occupied bin, Hp*Wp * box_px + Hp*W' * box_mid + nwin * box_out + M * box_win
    - slide:     see :func:`slide_cost`; only considered when ``slide`` is not None
    """

    bincount_px: float
    bincount_bin: float
    sort_px: float
    box_px: float
    box_mid: float = 0.0
    box_out: float = 0.0
    box_win: float = 0.0
    slide: SlideCosts | None = None


def slide_feasible(n: int, out_w: int, n_bins: int, kernel_size: int, stride: int) -> bool:
    """Sliding pays off only for overlapping windows, and keeps one histogram per window of a row."""
    return stride < kernel_size and n * out_w * n_bins <= SLIDE_MAX_ENTRIES


def slide_band_rows(n: int, out_h: int, out_w: int, kernel_size: int, stride: int, n_bins: int) -> int:
    """Output rows per band of the "slide" method.

    Each band starts with a full histogram count, (k^2 + bins) per window, and
    then slides, 2 * s * k updates per window but a fixed number of NumPy calls
    per row. Longer bands amortize the start, shorter ones mean fewer, longer
    calls; the optimum is ~sqrt(windows * (k^2 + bins) / (2 * s * k) / 2000)
    (fitted on 256-2048 px images, k = 15-64, s = 1-8). Memory caps the number of bands.
    """
    k, s = kernel_size, stride
    nwin = n * out_h * out_w
    rows = round(math.sqrt(nwin * (k * k + n_bins) / (2 * s * k) / 2000))
    max_bands = max(1, SLIDE_MAX_ENTRIES // (n * out_w * n_bins))
    return min(out_h, max(1, rows, -(-out_h // max_bands)))


def slide_bands(
    n: int, out_h: int, out_w: int, kernel_size: int, stride: int, n_bins: int, bands: int | None = None
) -> tuple[int, int, int]:
    """Band layout of the "slide" method: ``(nb, band, need_h)``.

    ``nb`` bands of ``band`` output rows each (``bands`` overrides the default of
    :func:`slide_band_rows`), and the number of input rows ``need_h`` the last band reads.
    """
    nb = bands or -(-out_h // slide_band_rows(n, out_h, out_w, kernel_size, stride, n_bins))
    band = -(-out_h // nb)
    nb = -(-out_h // band)
    return nb, band, (nb * band - 1) * stride + kernel_size


def slide_cost(n: int, out_h: int, out_w: int, kernel_size: int, stride: int, n_bins: int, costs: SlideCosts) -> float:
    """Estimated ns of the "slide" method."""
    k, s = kernel_size, stride
    rows = slide_band_rows(n, out_h, out_w, k, s, n_bins)
    nwin = n * out_h * out_w
    start = nwin / rows * (k * k * costs.start_px + n_bins * costs.start_bin)  # one full count per band
    updates = nwin * 2 * s * k * costs.update
    calls = rows * 2 * s * k * costs.calls_per_step * costs.call_ns  # call overhead per update step
    return start + updates + calls


def choose_map_method(
    costs: MapCosts,
    n: int,
    hp: int,
    wp: int,
    out_h: int,
    out_w: int,
    kernel_size: int,
    n_bins: int,
    present_bins: int | None = None,
    allow_boxfilter: bool = True,
    stride: int | None = None,
) -> str:
    """Pick the cheapest windowed-histogram algorithm (all give identical results).

    - bincount:  histogram of every window at once
    - sort:      sort every window and count runs, independent of the number of bins
    - boxfilter: one box filter per occupied bin, independent of kernel size/stride
    - slide:     carry each histogram down the image, O(s * k) per window instead of O(k^2)
    """
    kk = kernel_size * kernel_size
    nwin = n * out_h * out_w
    m = nwin * kk
    cost = {
        "bincount": m * costs.bincount_px + nwin * n_bins * costs.bincount_bin,
        "sort": m * math.log2(max(kk, 2)) * costs.sort_px,
    }
    if allow_boxfilter:
        per_bin = n * (hp * wp * costs.box_px + hp * out_w * costs.box_mid) + nwin * costs.box_out + m * costs.box_win
        cost["boxfilter"] = (present_bins or n_bins) * per_bin
    if costs.slide is not None and stride is not None and slide_feasible(n, out_w, n_bins, kernel_size, stride):
        cost["slide"] = slide_cost(n, out_h, out_w, kernel_size, stride, n_bins, costs.slide)
    return min(cost, key=cost.__getitem__)


def feasible_method(
    method: str,
    n: int,
    out_w: int,
    n_bins: int,
    max_box_bins: int | None = None,
    kernel_size: int = 0,
    stride: int = 0,
) -> str:
    """Swap a method whose memory would explode for huge bin counts (e.g. delentropy's
    2041^2 bins) for "sort", which gives identical results with memory independent of bins.
    "slide" without overlapping windows is plain "bincount"."""
    if method == "slide":
        if stride >= kernel_size:
            method = "bincount"
        elif not slide_feasible(n, out_w, n_bins, kernel_size, stride):
            return "sort"
    if method == "bincount" and n * out_w * n_bins > 8 * CHUNK_ELEMENTS:
        return "sort"
    if method == "boxfilter" and max_box_bins is not None and n_bins > max_box_bins:
        return "sort"
    return method


def row_chunks(out_h: int, per_row: int, budget: int = CHUNK_ELEMENTS):
    """Split output rows into chunks so each chunk materializes <= budget elements."""
    rows = max(1, budget // max(per_row, 1))
    for r0 in range(0, out_h, rows):
        yield r0, min(out_h, r0 + rows)
