"""Shannon entropy of per-image histograms of integer bin indices. Kernels are jit-compiled with static sizes."""

from __future__ import annotations

import math
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.scipy.special import xlogy

from ... import utils
from ...utils import (
    CHUNK_ELEMENTS,
    MapCosts,
    row_chunks,
    slide_bands,
    xlogx_diff_table,
    xlogx_table,
)

# Copied from the previous implementation (fitted on an Apple M-series CPU, XLA); boxfilter visits every bin (no
# sparsity under jit). CPU "slide" is left out of "auto" (slide=None): the native kernel is slower than
# bincount/sort there. An explicit method="slide" still runs it.
_COSTS_CPU = MapCosts(bincount_px=1.0, bincount_bin=0.3, sort_px=1.8, box_px=0.06, box_win=0.016, slide=None)
_COSTS_ACCEL = MapCosts(bincount_px=1.5, bincount_bin=0.05, sort_px=0.1, box_px=0.2, box_win=0.01)

_LN2 = math.log(2.0)
# the boxfilter counts bins in chunks under jit and cannot skip empty ones: beyond this many bins "sort" wins
MAX_BOX_BINS = 4096


@partial(jax.jit, static_argnames=("n_bins",))
def hist_entropy(idx: jax.Array, n_bins: int) -> jax.Array:
    """Shannon entropy (bits) of the per-image histogram of ``idx`` -> (N,) float32."""
    n = idx.shape[0]
    t = idx.shape[1] * idx.shape[2]
    flat = idx.reshape(n, -1).astype(jnp.int32) + (jnp.arange(n, dtype=jnp.int32) * n_bins)[:, None]
    c = jnp.bincount(flat.reshape(-1), length=n * n_bins).reshape(n, n_bins).astype(jnp.float32)
    s = xlogy(c, c).sum(1) / _LN2
    return jnp.maximum(math.log2(t) - s / t, 0.0)


# ------------------------------------------------------------------ windowed entropy
# The four *_sums functions below return S = sum_b c_b * log2(c_b) of the histogram of every window,
# shape (N, out_h, out_w), float32. ``idx`` is the (N, Hp, Wp) bin-index batch, already padded.
def window_grid(idx: jax.Array, kernel_size: int, stride: int) -> tuple[int, int]:
    """Output (rows, columns) of the windows over a padded batch."""
    return (idx.shape[1] - kernel_size) // stride + 1, (idx.shape[2] - kernel_size) // stride + 1


def _patches(rows: jax.Array, k: int, s: int):
    """(N, R, Wp) strip -> (N * R' * W', k * k) windows."""
    n, hp, wp = rows.shape
    out_h, out_w = (hp - k) // s + 1, (wp - k) // s + 1
    ri = (jnp.arange(out_h) * s)[:, None] + jnp.arange(k)
    ci = (jnp.arange(out_w) * s)[:, None] + jnp.arange(k)
    p = rows[:, ri[:, None, :, None], ci[None, :, None, :]]
    return p.reshape(-1, k * k), (n, out_h, out_w)


@partial(jax.jit, static_argnames=("k", "s", "n_bins"))
def _win_bincount(rows, lut, k, s, n_bins):
    p, shape = _patches(rows, k, s)
    nw = p.shape[0]
    keys = p.astype(jnp.int32) + (jnp.arange(nw, dtype=jnp.int32) * n_bins)[:, None]
    counts = jnp.bincount(keys.reshape(-1), length=nw * n_bins)
    return lut[counts].reshape(nw, n_bins).sum(1).reshape(shape)


@partial(jax.jit, static_argnames=("k", "s"))
def _win_sort(rows, dlut, k, s):
    # sum over sorted window of d[rank within run] == sum_b c_b log2 c_b
    p, shape = _patches(rows, k, s)
    kk = k * k
    p = jnp.sort(p, axis=1)
    start = jnp.concatenate([jnp.ones((p.shape[0], 1), bool), p[:, 1:] != p[:, :-1]], axis=1)
    pos = jnp.arange(kk, dtype=jnp.int32)
    run_start = lax.cummax(jnp.where(start, pos, 0), axis=1)
    return dlut[pos - run_start + 1].sum(1).reshape(shape)


@partial(jax.jit, static_argnames=("k", "s", "chunk"))
def _win_box(idx, b0, lut, k, s, chunk):
    bins = b0 + jnp.arange(chunk, dtype=jnp.int32)
    onehot = (idx[:, None].astype(jnp.int32) == bins[None, :, None, None]).astype(jnp.int32)
    counts = lax.reduce_window(onehot, np.int32(0), lax.add, (1, 1, k, k), (1, 1, s, s), "VALID")
    return lut[counts].sum(1)


def bincount_sums(idx: jax.Array, n_bins: int, kernel_size: int, stride: int) -> jax.Array:
    """Count every window's histogram at once with one bincount, a band of output rows at a time."""
    n = idx.shape[0]
    k, s = kernel_size, stride
    kk = k * k
    out_h, out_w = window_grid(idx, k, s)
    lut = jnp.asarray(xlogx_table(kk), dtype=jnp.float32)
    parts = [
        _win_bincount(idx[:, r0 * s : (r1 - 1) * s + k], lut, k=k, s=s, n_bins=n_bins)
        for r0, r1 in row_chunks(out_h, n * out_w * (kk + n_bins))
    ]
    return parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=1)


def sort_sums(idx: jax.Array, n_bins: int, kernel_size: int, stride: int) -> jax.Array:
    """Sort every window and sum a rank-difference table over each run; the cost does not depend on ``n_bins``."""
    n = idx.shape[0]
    k, s = kernel_size, stride
    kk = k * k
    out_h, out_w = window_grid(idx, k, s)
    dlut = jnp.asarray(xlogx_diff_table(kk), dtype=jnp.float32)
    parts = [
        _win_sort(idx[:, r0 * s : (r1 - 1) * s + k], dlut, k=k, s=s) for r0, r1 in row_chunks(out_h, n * out_w * kk * 3)
    ]
    return parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=1)


def boxfilter_sums(idx: jax.Array, n_bins: int, kernel_size: int, stride: int, hist=None) -> jax.Array:
    """One box filter per bin, counting that bin in every window; independent of kernel size.

    Under jit the bins are visited in fixed-size chunks, all of them: empty bins cannot be
    skipped, so ``hist`` (accepted for the shared signature) is not used.
    """
    n, hp, wp = idx.shape
    k, s = kernel_size, stride
    out_h, out_w = window_grid(idx, k, s)
    lut = jnp.asarray(xlogx_table(k * k), dtype=jnp.float32)
    chunk = int(min(n_bins, max(1, CHUNK_ELEMENTS // (n * hp * wp))))  # bins counted per call
    acc = jnp.zeros((n, out_h, out_w), jnp.float32)
    for b0 in range(0, n_bins, chunk):
        acc = acc + _win_box(idx, jnp.int32(b0), lut, k, s, chunk)
    return acc


def _two_sum_add(acc, comp, hi, lo):
    """``acc + comp += hi + lo`` with Neumaier (Kahan-Babuska) compensation: ``comp`` keeps the rounding errors."""
    total = acc + hi
    err = jnp.where(jnp.abs(acc) >= jnp.abs(hi), (acc - total) + hi, (hi - total) + acc)
    return total, comp + (err + lo)


@partial(jax.jit, static_argnames=("k", "s", "n_bins", "band", "nb", "out_w"))
def _slide(idx, t, inc_hi, inc_lo, k, s, n_bins, band, nb, out_w):
    """The sliding kernel on a batch padded to ``(nb * band - 1) * s + k`` rows -> (N, nb * band, out_w)."""
    n = idx.shape[0]
    kk = k * k
    idx = idx.astype(jnp.int32)
    scatter = {"indices_are_sorted": True, "unique_indices": True, "mode": "promise_in_bounds"}

    # initial histograms: the first window row of every band, counted at once
    starts = jnp.arange(nb, dtype=jnp.int32) * (band * s)
    rows = idx[:, starts[:, None] + jnp.arange(k)]  # (n, nb, k, wp)
    ci = (jnp.arange(out_w) * s)[:, None] + jnp.arange(k)  # (out_w, k)
    win = rows[:, :, :, ci]  # (n, nb, k, out_w, k)
    nwin = n * nb * out_w
    base = (jnp.arange(nwin, dtype=jnp.int32) * n_bins).reshape(n, nb, out_w)
    keys = win.transpose(0, 1, 3, 2, 4).reshape(n, nb, out_w, kk) + base[..., None]
    hist = jnp.bincount(keys.reshape(-1), length=nwin * n_bins).astype(jnp.int32)
    acc = t[hist].reshape(n, nb, out_w, n_bins).sum(-1)
    comp = jnp.zeros_like(acc)
    out = jnp.zeros((band, n, nb, out_w), jnp.float32).at[0].set(acc)
    cols = jnp.arange(out_w, dtype=jnp.int32) * s

    def update(u, carry, top):
        # pixel (top + i, j + s * w) leaves window w, pixel (top + k + i, j + s * w) enters it
        hist, acc, comp = carry
        i, j = u // k, u % k
        c_cols = (cols + j)[None, :]
        key = base + idx[:, (top + i)[:, None], c_cols]
        c = hist.at[key].get(**scatter)
        hist = hist.at[key].add(-1, **scatter)
        acc, comp = _two_sum_add(acc, comp, -inc_hi[c - 1], -inc_lo[c - 1])
        key = base + idx[:, (top + k + i)[:, None], c_cols]
        c = hist.at[key].get(**scatter)
        hist = hist.at[key].add(1, **scatter)
        acc, comp = _two_sum_add(acc, comp, inc_hi[c], inc_lo[c])
        return hist, acc, comp

    def step(st, carry):
        hist, acc, comp, out = carry
        top = starts + (st - 1) * s  # top row of every band's previous windows
        hist, acc, comp = lax.fori_loop(0, s * k, partial(update, top=top), (hist, acc, comp))
        return hist, acc, comp, out.at[st].set(acc + comp)

    out = lax.fori_loop(1, band, step, (hist, acc, comp, out))[3]
    return out.transpose(1, 2, 0, 3).reshape(n, nb * band, out_w)


def slide_sums(
    idx: jax.Array,
    n_bins: int,
    kernel_size: int,
    stride: int,
    out_h: int,
    out_w: int,
    bands: int | None = None,
) -> jax.Array:
    """Carry each window's histogram down the image instead of recounting it.

    The algorithm of the NumPy ``slide_sums``, in JAX: moving a window by ``s`` rows removes
    ``s * k`` pixels and adds ``s * k`` pixels, so a window costs O(s * k) updates instead of
    O(k^2). All windows of an output row move together, and the output rows are split into
    bands that slide in parallel. Within one scatter each window receives exactly one pixel, so
    the keys are unique and ``hist.at[key].add(+-1)`` stays exact.

    The running sum S stays float32 (no x64): each increment is split into a float32 head and
    tail and added with Neumaier compensation, so hundreds of steps add no visible drift.
    ``bands`` overrides the number of bands (default: see ``utils.slide_band_rows``).
    """
    n, hp = idx.shape[:2]
    k, s = kernel_size, stride
    kk = k * k

    nb, band, need_h = slide_bands(n, out_h, out_w, k, s, n_bins, bands)
    if need_h > hp:  # rows past the last band's end are computed on zeros and cropped
        idx = jnp.pad(idx, ((0, 0), (0, need_h - hp), (0, 0)))

    t = xlogx_table(kk)
    inc = np.diff(t)  # inc[c] = t[c + 1] - t[c], float64
    inc_hi = inc.astype(np.float32)
    inc_lo = (inc - inc_hi).astype(np.float32)
    sums = _slide(
        idx,
        jnp.asarray(t, dtype=jnp.float32),
        jnp.asarray(inc_hi),
        jnp.asarray(inc_lo),
        k=k,
        s=s,
        n_bins=n_bins,
        band=band,
        nb=nb,
        out_w=out_w,
    )
    return sums[:, :out_h]


def choose(idx: jax.Array, n_bins: int, kernel_size: int, stride: int) -> tuple[str, None]:
    """Pick the cheapest method for these windows; no histogram is counted (the boxfilter visits every bin)."""
    n, hp, wp = idx.shape
    out_h, out_w = window_grid(idx, kernel_size, stride)
    on_cpu = all(d.platform == "cpu" for d in idx.devices())
    costs = _COSTS_CPU if on_cpu else _COSTS_ACCEL
    method = utils.choose_map_method(
        costs, n, hp, wp, out_h, out_w, kernel_size, n_bins, allow_boxfilter=n_bins <= MAX_BOX_BINS, stride=stride
    )
    return method, None


# the step after the (Python-dispatched) window kernels: one compiled call instead of three or four eager ones.
# kk and log2(kk) are traced, not static: as constants XLA:CPU rewrites "log2(kk) - sums / kk" (last-bit changes)
@partial(jax.jit, static_argnames=("scale",))
def _sums_to_entropy(sums: jax.Array, log2_kk: float, kk: int, scale: float | None) -> jax.Array:
    value = jnp.maximum(log2_kk - sums / kk, 0.0)
    return value if scale is None else value * scale


def windowed_entropy(
    idx: jax.Array, n_bins: int, kernel_size: int, stride: int, method: str = "auto", scale: float | None = None
) -> jax.Array:
    """Entropy (bits, float32) of the histogram of every window of a padded (N, Hp, Wp) bin-index batch,
    multiplied by ``scale`` when given.

    The method choice, row chunking and slide bands depend on the device and sizes, so this stays
    Python; each kernel it calls is jit-compiled.
    """
    n = idx.shape[0]
    k = kernel_size
    out_h, out_w = window_grid(idx, k, stride)
    hist = None
    if method == "auto":
        method, hist = choose(idx, n_bins, k, stride)
    method = utils.feasible_method(method, n, out_w, n_bins, max_box_bins=MAX_BOX_BINS, kernel_size=k, stride=stride)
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
    return _sums_to_entropy(sums, math.log2(k * k), k * k, scale)
