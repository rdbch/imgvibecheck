"""Shannon entropy of per-image histograms of integer bin indices."""

from __future__ import annotations

import math
from dataclasses import replace

import torch
import torch.nn.functional as F

from ... import utils
from ...utils import CHUNK_ELEMENTS, NUMPY_SLIDE, MapCosts, row_chunks, slide_bands, xlogx_table
from ..numpy import histogram as numpy_histogram

# Copied from the previous implementation (fitted on Apple M-series CPU / MPS); accelerators sort small segments
# very fast. CPU "slide" is left out of "auto" (slide=None): the native kernel is slower than bincount/sort there.
# An explicit method="slide" still runs it.
_COSTS_CPU = MapCosts(bincount_px=1.0, bincount_bin=0.4, sort_px=0.8, box_px=0.3, box_win=0.09, slide=None)
_COSTS_ACCEL = MapCosts(bincount_px=1.5, bincount_bin=0.05, sort_px=0.1, box_px=0.2, box_win=0.01)
# Apple silicon shares memory between CPU and GPU, so the host NumPy "slide" kernel (NUMPY_SLIDE, fitted on an
# Apple M-series CPU) costs no transfer
_COSTS_MPS = replace(_COSTS_ACCEL, slide=NUMPY_SLIDE)

_LN2 = math.log(2.0)
_LUTS: dict[tuple[int, str], torch.Tensor] = {}


def bincount(x: torch.Tensor, length: int) -> torch.Tensor:
    """Exact integer histogram of all of ``x``, (length,).

    scatter_add is much faster than bincount on MPS and for large key ranges;
    bincount wins for small histograms on CPU.
    """
    x = x.reshape(-1)
    # bincount's output length depends on the data: compiled code uses scatter_add
    if x.device.type == "cpu" and length <= 65536 and not torch.compiler.is_compiling():
        return torch.bincount(x, minlength=length)
    one = torch.ones(1, dtype=torch.int32, device=x.device).expand(x.numel())
    return torch.zeros(length, dtype=torch.int32, device=x.device).scatter_add_(0, x.long(), one)


def xlogx_lut(n: int, device: torch.device) -> torch.Tensor:
    """:func:`utils.xlogx_table` on ``device``, cached; float64 (float32 on MPS, which has no float64)."""
    key = (n, str(device))
    lut = _LUTS.get(key)
    if lut is None:
        dtype = torch.float32 if device.type == "mps" else torch.float64
        lut = _LUTS[key] = torch.as_tensor(xlogx_table(n), dtype=dtype, device=device)
    return lut


def hist_entropy(idx: torch.Tensor, n_bins: int) -> torch.Tensor:
    """Shannon entropy (bits) of the per-image histogram of ``idx`` -> (N,) float32."""
    n = idx.shape[0]
    t = idx.shape[1] * idx.shape[2]
    flat = idx.reshape(n, -1).long()
    if n > 1:
        flat = flat + (torch.arange(n, device=idx.device) * n_bins)[:, None]
    c = bincount(flat, n * n_bins).reshape(n, n_bins)
    c = c.to(torch.float32 if idx.device.type == "mps" else torch.float64)
    s = torch.special.xlogy(c, c).sum(1) / _LN2
    return (math.log2(t) - s / t).clamp_(min=0).float()


# ------------------------------------------------------------------ windowed entropy
# The four *_sums functions below return S = sum_b c_b * log2(c_b) of the histogram of every window,
# shape (N, out_h, out_w), float64 (float32 on MPS). ``idx`` is the (N, Hp, Wp) bin-index batch, already padded.
def window_grid(idx: torch.Tensor, kernel_size: int, stride: int) -> tuple[int, int]:
    """Output (rows, columns) of the windows over a padded batch."""
    return (idx.shape[1] - kernel_size) // stride + 1, (idx.shape[2] - kernel_size) // stride + 1


def bincount_sums(idx: torch.Tensor, n_bins: int, kernel_size: int, stride: int) -> torch.Tensor:
    """Count every window's histogram at once with one bincount, a band of output rows at a time."""
    n = idx.shape[0]
    k, s = kernel_size, stride
    kk = k * k
    out_h, out_w = window_grid(idx, k, s)
    lut = xlogx_lut(kk, idx.device)
    acc = torch.empty((n, out_h, out_w), dtype=lut.dtype, device=idx.device)
    for r0, r1 in row_chunks(out_h, n * out_w * (kk + n_bins)):
        rows = idx[:, r0 * s : (r1 - 1) * s + k]
        p = rows.unfold(1, k, s).unfold(2, k, s).reshape(-1, kk).long()
        nw = p.shape[0]
        keys = p + (torch.arange(nw, device=idx.device) * n_bins)[:, None]
        counts = bincount(keys, nw * n_bins)
        acc[:, r0:r1] = lut[counts].reshape(nw, n_bins).sum(1).reshape(n, r1 - r0, out_w)
    return acc


def sort_sums(idx: torch.Tensor, n_bins: int, kernel_size: int, stride: int) -> torch.Tensor:
    """Sort every window and measure the runs of equal values; the cost does not depend on ``n_bins``."""
    n = idx.shape[0]
    k, s = kernel_size, stride
    kk = k * k
    out_h, out_w = window_grid(idx, k, s)
    lut = xlogx_lut(kk, idx.device)
    acc = torch.empty((n, out_h, out_w), dtype=lut.dtype, device=idx.device)
    for r0, r1 in row_chunks(out_h, n * out_w * kk * 3):
        rows = idx[:, r0 * s : (r1 - 1) * s + k]
        p = rows.unfold(1, k, s).unfold(2, k, s).reshape(-1, kk).to(torch.int32)
        nw = p.shape[0]
        flat = torch.sort(p, dim=1).values.reshape(-1)
        start = torch.ones_like(flat, dtype=torch.bool)
        start[1:] = flat[1:] != flat[:-1]
        start[::kk] = True
        starts = torch.nonzero(start).squeeze(1)
        lengths = torch.diff(starts, append=starts.new_tensor([flat.numel()]))
        s_win = torch.zeros(nw, dtype=lut.dtype, device=idx.device).index_add_(0, starts // kk, lut[lengths])
        acc[:, r0:r1] = s_win.reshape(n, r1 - r0, out_w)
    return acc


def boxfilter_sums(idx: torch.Tensor, n_bins: int, kernel_size: int, stride: int, hist=None) -> torch.Tensor:
    """One box filter per occupied bin, counting that bin in every window; independent of kernel size."""
    n, hp, wp = idx.shape
    k, s = kernel_size, stride
    kk = k * k
    out_h, out_w = window_grid(idx, k, s)
    lut = xlogx_lut(kk, idx.device)
    if hist is None:
        hist = bincount(idx, n_bins)
    bins = torch.nonzero(hist).squeeze(1).to(idx.dtype if idx.dtype != torch.uint8 else torch.int32)
    idx = idx if idx.dtype != torch.uint8 else idx.to(torch.int32)
    chunk = max(1, CHUNK_ELEMENTS // (n * hp * wp))  # bins counted per avg_pool2d call
    acc = torch.zeros((n, out_h, out_w), dtype=lut.dtype, device=idx.device)
    for b0 in range(0, bins.numel(), chunk):
        b = bins[b0 : b0 + chunk]
        onehot = (idx[:, None] == b[None, :, None, None]).float()
        counts = (F.avg_pool2d(onehot, k, s) * kk).round_().long()
        acc += lut[counts].sum(1)
    return acc


def slide_sums(
    idx: torch.Tensor,
    n_bins: int,
    kernel_size: int,
    stride: int,
    out_h: int,
    out_w: int,
    bands: int | None = None,
) -> torch.Tensor:
    """Carry each window's histogram down the image instead of recounting it.

    The algorithm of the NumPy ``slide_sums``, in torch: moving a window by ``s`` rows removes
    ``s * k`` pixels and adds ``s * k`` pixels, so a window costs O(s * k) updates instead of
    O(k^2). The running sum S is updated with the same increments, in float64, so hundreds of
    steps add no visible drift. All windows of an output row move together, and the output rows
    are split into bands that slide in parallel. Within one indexed assignment each window
    receives exactly one pixel, so ``hist[key] = c +- 1`` never has duplicate keys and stays exact.

    On MPS (no float64) the NumPy kernel runs on the host and the result stays there, float64.
    ``bands`` overrides the number of bands (default: see ``utils.slide_band_rows``).
    """
    if idx.device.type == "mps":
        sums = numpy_histogram.slide_sums(idx.cpu().numpy(), n_bins, kernel_size, stride, out_h, out_w, bands)
        return torch.from_numpy(sums)
    n, hp, wp = idx.shape
    k, s = kernel_size, stride
    kk = k * k
    dev = idx.device

    nb, band, need_h = slide_bands(n, out_h, out_w, k, s, n_bins, bands)
    if need_h > hp:  # rows past the last band's end are computed on zeros and cropped
        idx = torch.cat([idx, idx.new_zeros((n, need_h - hp, wp))], dim=1)

    t = xlogx_lut(kk, dev)
    inc = torch.diff(t)  # inc[c] = t[c + 1] - t[c]

    # initial histograms: the first window row of every band, counted at once
    starts = torch.arange(nb, device=dev) * (band * s)
    rows = idx[:, starts[:, None] + torch.arange(k, device=dev)]  # (n, nb, k, wp)
    win = rows.unfold(3, k, s)[:, :, :, :out_w]  # (n, nb, k, out_w, k)
    nwin = n * nb * out_w
    base = (torch.arange(nwin, device=dev) * n_bins).reshape(n, nb, out_w)
    keys = win.permute(0, 1, 3, 2, 4).reshape(n, nb, out_w, kk) + base[..., None]
    hist = bincount(keys, nwin * n_bins).to(torch.int32)
    acc = t[hist].reshape(n, nb, out_w, n_bins).sum(-1)

    out = torch.empty((n, nb, band, out_w), dtype=t.dtype, device=dev)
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


def choose(idx: torch.Tensor, n_bins: int, kernel_size: int, stride: int) -> tuple[str, torch.Tensor | None]:
    """Pick the cheapest method for these windows; also returns the whole-batch histogram, if counted."""
    n, hp, wp = idx.shape
    k, s = kernel_size, stride
    out_h, out_w = window_grid(idx, k, s)
    dev = idx.device
    hist = present = None
    # the number of occupied bins only matters for the boxfilter, which can't win with huge
    # bin counts (delentropy): skip that histogram, a 4M-bin scatter costs more than the map
    allow_box = n_bins <= 4096
    if allow_box and (dev.type == "cpu" or n_bins > 1024):
        hist = bincount(idx, n_bins)
        present = int((hist > 0).sum())
    costs = {"cpu": _COSTS_CPU, "mps": _COSTS_MPS}.get(dev.type, _COSTS_ACCEL)
    method = utils.choose_map_method(
        costs, n, hp, wp, out_h, out_w, k, n_bins, present_bins=present, allow_boxfilter=allow_box, stride=s
    )
    return method, hist


def windowed_entropy(
    idx: torch.Tensor, n_bins: int, kernel_size: int, stride: int, method: str = "auto"
) -> torch.Tensor:
    """Entropy (bits, float32) of the histogram of every window of a padded (N, Hp, Wp) bin-index batch."""
    n = idx.shape[0]
    k = kernel_size
    out_h, out_w = window_grid(idx, k, stride)
    hist = None
    if method == "auto":
        method, hist = choose(idx, n_bins, k, stride)
    method = utils.feasible_method(method, n, out_w, n_bins, kernel_size=k, stride=stride)
    if method == "slide":
        sums = slide_sums(idx, n_bins, k, stride, out_h, out_w)
    elif method == "boxfilter":
        sums = boxfilter_sums(idx, n_bins, k, stride, hist)
    elif method == "bincount":
        sums = bincount_sums(idx, n_bins, k, stride)
    elif method == "sort":
        sums = sort_sums(idx, n_bins, k, stride)
    else:
        raise ValueError(f"unknown method {method!r}")
    # sums of the MPS "slide" are on the host: float64 math there, then back to the device
    return (math.log2(k * k) - sums / (k * k)).clamp_(min=0).float().to(idx.device)
