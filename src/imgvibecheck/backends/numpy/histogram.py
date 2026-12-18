"""Shannon entropy of per-image histograms of integer bin indices."""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from ... import utils
from ...utils import MapCosts, row_chunks, slide_bands, xlogx_table
from .mean import box_sum

# fitted on an Apple M-series CPU, see src/benchmarks/bench.py
COSTS = MapCosts(
    bincount_px=2.1, bincount_bin=1.25, sort_px=1.8, box_px=1.6, box_mid=3.0, box_out=3.0, slide=utils.NUMPY_SLIDE
)


def hist_uint8(idx: np.ndarray, n_bins: int) -> np.ndarray:
    """Per-image histogram of an (N, H, W) uint8 batch, (N, n_bins)."""
    from PIL import Image

    if n_bins <= 256:  # PIL's C histogram is ~5x faster than np.bincount
        return np.array([Image.fromarray(np.ascontiguousarray(im)).histogram()[:n_bins] for im in idx])
    return np.stack([np.bincount(im.ravel(), minlength=n_bins) for im in idx])


def hist_entropy(idx: np.ndarray, n_bins: int) -> np.ndarray:
    """Shannon entropy (bits) of the per-image histogram of ``idx`` -> (N,)."""
    n = idx.shape[0]
    t = idx.shape[1] * idx.shape[2]
    if n > 1 and n_bins > 65536:  # huge sparse histograms (delentropy): one image at a time
        return np.concatenate([hist_entropy(im[None], n_bins) for im in idx])
    if idx.dtype == np.uint8:
        c = hist_uint8(idx, n_bins)
    elif n == 1:
        c = np.bincount(idx.ravel(), minlength=n_bins)[None]
    else:
        flat = idx.reshape(n, -1) + (np.arange(n, dtype=np.intp) * n_bins)[:, None]
        c = np.bincount(flat.ravel(), minlength=n * n_bins).reshape(n, n_bins)
    # only occupied bins contribute; skipping empty ones matters for huge (sparse) histograms
    if n == 1:
        z = c[c != 0].astype(np.float64)  # 2x faster than flatnonzero on 4M-bin histograms
        s = np.array([np.dot(z, np.log2(z))])
    else:
        pos = np.flatnonzero(c)
        z = c.ravel()[pos].astype(np.float64)
        s = np.bincount(pos // n_bins, weights=z * np.log2(z), minlength=n)
    return np.maximum(np.log2(t) - s / t, 0.0)


# ------------------------------------------------------------------ windowed entropy
# The four *_sums functions below return S = sum_b c_b * log2(c_b) of the histogram of every window,
# shape (N, out_h, out_w) float64. ``idx`` is the (N, Hp, Wp) bin-index batch, already padded.
def compact(idx: np.ndarray, n_bins: int) -> np.ndarray:
    """Smallest unsigned dtype holding the bin indices (faster sorts and copies)."""
    if n_bins <= 256:
        dtype = np.uint8
    elif n_bins <= 65536:
        dtype = np.uint16
    else:
        return idx
    return idx.astype(dtype, copy=False)


def window_grid(idx: np.ndarray, kernel_size: int, stride: int) -> tuple[int, int]:
    """Output (rows, columns) of the windows over a padded batch."""
    return (idx.shape[1] - kernel_size) // stride + 1, (idx.shape[2] - kernel_size) // stride + 1


def bincount_sums(idx: np.ndarray, n_bins: int, kernel_size: int, stride: int) -> np.ndarray:
    """Count every window's histogram at once with one ``np.bincount``, a band of output rows at a time."""
    n = idx.shape[0]
    k = kernel_size
    kk = k * k
    out_h, out_w = window_grid(idx, k, stride)
    idx = compact(idx, n_bins)
    windows = sliding_window_view(idx, (k, k), axis=(1, 2))[:, ::stride, ::stride]
    lut = xlogx_table(kk)
    acc = np.empty((n, out_h, out_w))
    for r0, r1 in row_chunks(out_h, n * out_w * (kk + n_bins)):
        p = windows[:, r0:r1].reshape(-1, kk)
        nw = p.shape[0]
        keys = p + (np.arange(nw, dtype=np.intp) * n_bins)[:, None]
        counts = np.bincount(keys.ravel(), minlength=nw * n_bins)
        acc[:, r0:r1] = np.take(lut, counts).reshape(nw, n_bins).sum(1).reshape(n, r1 - r0, out_w)
    return acc


def sort_sums(idx: np.ndarray, n_bins: int, kernel_size: int, stride: int) -> np.ndarray:
    """Sort every window and measure the runs of equal values; the cost does not depend on ``n_bins``."""
    n = idx.shape[0]
    k = kernel_size
    kk = k * k
    out_h, out_w = window_grid(idx, k, stride)
    idx = compact(idx, n_bins)
    windows = sliding_window_view(idx, (k, k), axis=(1, 2))[:, ::stride, ::stride]
    lut = xlogx_table(kk)
    acc = np.empty((n, out_h, out_w))
    for r0, r1 in row_chunks(out_h, n * out_w * kk * 3):
        p = np.array(windows[:, r0:r1].reshape(-1, kk))  # writable copy
        p.sort(axis=1)
        nw = p.shape[0]
        flat = p.ravel()
        start = np.empty(flat.size, dtype=bool)
        start[0] = True
        np.not_equal(flat[1:], flat[:-1], out=start[1:])
        start[::kk] = True
        starts = np.flatnonzero(start)
        lengths = np.diff(starts, append=flat.size)
        s_win = np.bincount(starts // kk, weights=np.take(lut, lengths), minlength=nw)
        acc[:, r0:r1] = s_win.reshape(n, r1 - r0, out_w)
    return acc


def boxfilter_sums(idx: np.ndarray, n_bins: int, kernel_size: int, stride: int, hist=None) -> np.ndarray:
    """One box filter per occupied bin, counting that bin in every window; independent of kernel size."""
    n = idx.shape[0]
    out_h, out_w = window_grid(idx, kernel_size, stride)
    idx = compact(idx, n_bins)
    if hist is None:
        hist = global_hist(idx, n_bins)
    lut = xlogx_table(kernel_size * kernel_size)
    acc = np.zeros((n, out_h, out_w))
    for b in np.flatnonzero(hist):
        counts = box_sum(idx == b, kernel_size, stride, out_h, out_w, np.int32)
        acc += np.take(lut, counts)
    return acc


def slide_sums(
    idx: np.ndarray, n_bins: int, kernel_size: int, stride: int, out_h: int, out_w: int, bands: int | None = None
) -> np.ndarray:
    """Carry each window's histogram down the image instead of recounting it.

    Moving a window by ``s`` rows removes ``s * k`` pixels and adds ``s * k`` pixels, so a window
    costs O(s * k) updates instead of O(k^2). The running sum S is updated with the same
    increments. All windows of an output row move together, and the output rows are split into
    bands that slide in parallel, so every NumPy call works on long vectors. Within one call each
    window receives exactly one pixel, so the scattered histogram updates never collide.

    ``bands`` overrides the number of bands (default: see ``utils.slide_band_rows``).
    """
    n, hp, wp = idx.shape
    k, s = kernel_size, stride
    kk = k * k

    nb, band, need_h = slide_bands(n, out_h, out_w, k, s, n_bins, bands)
    if need_h > hp:  # rows past the last band's end are computed on zeros and cropped
        idx = np.concatenate([idx, np.zeros((n, need_h - hp, wp), idx.dtype)], axis=1)

    t = xlogx_table(kk)
    inc = np.diff(t)  # inc[c] = t[c + 1] - t[c]

    # initial histograms: the first window row of every band, counted at once
    starts = np.arange(nb) * band * s
    rows = idx[:, starts[:, None] + np.arange(k)]  # (n, nb, k, wp)
    win = sliding_window_view(rows, k, axis=3)[:, :, :, ::s][:, :, :, :out_w]  # (n, nb, k, out_w, k)
    nwin = n * nb * out_w
    base = (np.arange(nwin, dtype=np.intp) * n_bins).reshape(n, nb, out_w)
    keys = win.transpose(0, 1, 3, 2, 4).reshape(n, nb, out_w, kk) + base[..., None]
    hist = np.bincount(keys.ravel(), minlength=nwin * n_bins)
    acc = t[hist].reshape(n, nb, out_w, n_bins).sum(-1)
    hist = hist.astype(np.uint16 if kk < 65535 else np.int32)

    out = np.empty((n, nb, band, out_w))
    out[:, :, 0] = acc
    hi = (out_w - 1) * s + 1
    for step in range(1, band):
        top = starts + (step - 1) * s  # top row of every band's previous windows
        for i in range(s):
            leaving, entering = idx[:, top + i], idx[:, top + k + i]  # (n, nb, wp)
            for j in range(k):
                key = base + leaving[:, :, j : j + hi : s]
                c = hist[key]
                hist[key] = c - 1
                acc -= inc[c - 1]
                key = base + entering[:, :, j : j + hi : s]
                c = hist[key]
                hist[key] = c + 1
                acc += inc[c]
        out[:, :, step] = acc
    return out.reshape(n, nb * band, out_w)[:, :out_h]


def global_hist(idx: np.ndarray, n_bins: int) -> np.ndarray:
    """Histogram of the whole batch, (n_bins,)."""
    return hist_uint8(idx, n_bins).sum(0) if idx.dtype == np.uint8 else np.bincount(idx.ravel(), minlength=n_bins)


def choose(idx: np.ndarray, n_bins: int, kernel_size: int, stride: int) -> tuple[str, np.ndarray]:
    """Pick the cheapest method for these windows; also returns the whole-image histogram for boxfilter."""
    n, hp, wp = idx.shape
    out_h, out_w = window_grid(idx, kernel_size, stride)
    hist = global_hist(compact(idx, n_bins), n_bins)
    method = utils.choose_map_method(
        COSTS, n, hp, wp, out_h, out_w, kernel_size, n_bins, present_bins=int(np.count_nonzero(hist)), stride=stride
    )
    return method, hist


def windowed_entropy(idx: np.ndarray, n_bins: int, kernel_size: int, stride: int, method: str = "auto") -> np.ndarray:
    """Entropy (bits) of the histogram of every window of a padded (N, Hp, Wp) bin-index batch."""
    n = idx.shape[0]
    k = kernel_size
    out_h, out_w = window_grid(idx, k, stride)
    hist = None
    if method == "auto":
        method, hist = choose(idx, n_bins, k, stride)
    method = utils.feasible_method(method, n, out_w, n_bins, kernel_size=k, stride=stride)
    if method == "slide":
        sums = slide_sums(compact(idx, n_bins), n_bins, k, stride, out_h, out_w)
    elif method == "boxfilter":
        sums = boxfilter_sums(idx, n_bins, k, stride, hist)
    elif method == "bincount":
        sums = bincount_sums(idx, n_bins, k, stride)
    elif method == "sort":
        sums = sort_sums(idx, n_bins, k, stride)
    else:
        raise ValueError(f"unknown method {method!r}")
    return np.maximum(np.log2(k * k) - sums / (k * k), 0.0)
