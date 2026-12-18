# Getting started with imgvibecheck

This guide picks up where the [README](../README.md) stops. It assumes
`imgvibecheck` is installed and that you have run the quick start.

- [1. What you can pass in, and what comes back](#1-what-you-can-pass-in-and-what-comes-back)
- [2. Metrics](#2-metrics)
- [3. Complexity maps](#3-complexity-maps)
- [4. Pre-blur](#4-pre-blur)
- [5. Backends and devices](#5-backends-and-devices)
- [6. Metric classes](#6-metric-classes)
- [7. Dataset statistics](#7-dataset-statistics)
- [8. Command line](#8-command-line)
- [9. Performance](#9-performance)
- [10. Development](#10-development)
- [Citation](#citation)

## 1. What you can pass in, and what comes back

Every function accepts a PIL image, a NumPy array, a PyTorch tensor or a JAX
array. File paths are not accepted: load images with the decoder of your choice
(PIL, OpenCV, torchvision, DALI, ...) and pass the result.

| Layout | Read as |
|---|---|
| `(H, W)` | one grayscale image |
| `(H, W, C)`, `(C, H, W)` | one color image, `C` in {1, 3, 4} (alpha is ignored) |
| `(N, H, W)` | a batch of grayscale images |
| `(N, C, H, W)`, `(N, H, W, C)` | a batch of color images |

Results come back in the input's framework, on the input's device:

| Input | `ivc.<metric>` | `ivc.maps.<metric>` |
|---|---|---|
| PIL image, NumPy image | `float` | `np.ndarray (H', W')` |
| NumPy batch | `np.ndarray (N,)` | `np.ndarray (N, H', W')` |
| `torch.Tensor` | `torch.Tensor`, same device | `torch.Tensor`, same device |
| `jax.Array` | `jax.Array` | `jax.Array` |

```python
import numpy as np
import imgvibecheck as ivc

img = np.random.default_rng(0).integers(0, 256, (128, 128, 3), dtype=np.uint8)
batch = np.stack([img, img[::-1]])        # (N, H, W, 3)

ivc.delentropy(img)                       # float
ivc.delentropy(batch)                     # np.ndarray (2,)
ivc.maps.entropy(batch, kernel_size=32)   # np.ndarray (2, H', W')
```

> [!IMPORTANT]
> - Integer images are read as `[0, dtype max]`. **Float images must be in
>   `[0, 1]`.** A float image in `[0, 255]` is not rejected, but it gives
>   meaningless scores.
> - Color is converted to gray with the ITU-R 601 weights, bit-identical to
>   PIL's `"L"` mode.
> - A grayscale batch with `N` in {1, 3, 4} is ambiguous: pass it as
>   `(N, 1, H, W)`.

## 2. Metrics

| Metric | Measures | Parameters (default) | Range |
|---|---|---|---|
| `entropy` | Shannon entropy of the grayscale intensity histogram | `bins=256` | `[0, log2(bins)]` bits |
| `edge_density` | Fraction of pixels whose Sobel gradient magnitude exceeds `threshold`; the mean magnitude if `threshold=None` | `threshold=0.1` | `[0, 1]` |
| `delentropy` | Delentropy: half the entropy of the joint histogram of the Sobel gradients `(dI/dx, dI/dy)` | `bins=2041` (per axis) | `[0, log2(bins)]` bits |
| `laplacian` | Variance of the 4-neighbour Laplacian `[[0,1,0],[1,-4,1],[0,1,0]]`: sharpness and fine detail | none | `[0, 16]` |

Every metric also accepts `normalize=True`, which rescales the score to
`[0, 1]`. `ivc.list_metrics()` returns the metric names.

How they are computed:

- **Gradients** are 3x3 Sobel with reflected borders, bit-identical to
  `cv2.Sobel`. Magnitudes are scaled so a black-to-white step edge gives 1.
- **Delentropy keeps the full gradient range.** For uint8 images the Sobel
  gradients are integers in `[-1020, 1020]`. With `bins=2041` each value gets
  its own bin, so strong edges are never dropped. Fewer bins is faster but
  coarser.
- **The Laplacian** uses intensities in `[0, 1]`. For a uint8 image it equals
  `cv2.Laplacian(gray, cv2.CV_64F, ksize=1).var() / 255**2`.
- **uint8 images use exact integer arithmetic** wherever possible: gray
  conversion, quantization, gradients and edge thresholding. That's why
  results are bit-identical across backends.

## 3. Complexity maps

`ivc.maps.<metric>` evaluates a metric in every `kernel_size x kernel_size`
window:

```python
# windows fully inside the image -> ((H - k) // s + 1, (W - k) // s + 1)
cmap = ivc.maps.entropy(img, kernel_size=32, stride=16)

# reflect-padded and aligned with the pixels -> (ceil(H / s), ceil(W / s))
heatmap = ivc.maps.edge_density(img, kernel_size=15, stride=1, padding="same")
```

`stride` defaults to `kernel_size // 2`. With `padding="same"` and `stride=1`,
the map has the image's resolution, so you can overlay it directly.

### Map algorithms

For the histogram metrics (`entropy`, `delentropy`), maps use one of four
exact algorithms. All four give identical results. By default
(`method="auto"`) a per-backend cost model picks the fastest one; pass
`method=` to force one. `edge_density` and `laplacian` have no `method`.

| `method` | Strategy | Best for |
|---|---|---|
| `bincount` | Histogram of every window in one pass | Typical strided maps |
| `sort` | Sort each window and count runs; cost independent of the bin count | Delentropy (4.2M bins), GPUs |
| `boxfilter` | One box filter per occupied bin; cost independent of window size | Dense maps with few bins on GPUs |
| `slide` | Carry each window's histogram down the image, adding and removing only the pixels that enter and leave: O(s·k) per window instead of O(k²) | Dense and overlapping maps on CPU. Not delentropy at full `bins`: one histogram per window would not fit in memory |

## 4. Pre-blur

An optional Gaussian pre-blur suppresses sensor noise and compression
artifacts before the measurement. It works on every score and map:

```python
ivc.delentropy(img, blur=1.0, blur_ksize=3)
ivc.maps.delentropy(img, kernel_size=32, blur=1.0, blur_ksize=3)
```

`blur` is the Gaussian sigma and `blur_ksize` an odd kernel size (default
`2 * ceil(3 * sigma) + 1`). Borders follow OpenCV's default, so
`blur=1.0, blur_ksize=3` matches `cv2.GaussianBlur(img, (3, 3), 1.0)`:

- **float images:** identical
- **uint8 images:** within one gray level, because OpenCV uses fixed-point
  weights

With `ivc.laplacian`, the pre-blur gives a Laplacian-of-Gaussian.

## 5. Backends and devices

Every function and class takes `backend=` and `device=`:

```python
ivc.list_backends()       # ['numpy', 'torch', 'jax']: every known backend
ivc.available_backends()  # the ones whose framework is installed

ivc.entropy(img, backend="numpy")
ivc.entropy(img, backend="torch", device="cuda:1")   # or "mps" on Apple silicon
ivc.entropy(cuda_tensor)                             # stays on that GPU
```

With `backend="auto"` (the default):

- **PyTorch and JAX inputs** are processed by their own framework.
- **Other inputs** use the first of these that is available: PyTorch on CUDA,
  JAX on GPU/TPU, then NumPy.

To change that default for a whole run, set the `IMGVIBECHECK_BACKEND`
environment variable, for example `IMGVIBECHECK_BACKEND=numpy`.

PyTorch and JAX work the same way:

```python
import torch
batch = torch.rand(8, 3, 128, 128, device="cuda")     # (N, C, H, W), floats in [0, 1]
ivc.delentropy(batch)                     # torch.Tensor (8,), on the GPU
ivc.maps.entropy(batch, kernel_size=32)   # torch.Tensor (8, H', W'), on the GPU

import jax
batch = jax.random.uniform(jax.random.key(0), (8, 128, 128, 3))  # (N, H, W, C)
ivc.delentropy(batch)                     # jax.Array (8,)
```

### Faster repeated calls

**PyTorch: `ivc.set_torch_compile(True)`.** It's off by default; `False`
turns it back off. It runs the PyTorch backend's tensor math through
`torch.compile` on CUDA and CPU:

- **What is compiled:** the gray conversion, the blur, each metric's score and
  the per-pixel part of its map.
- **What stays uncompiled:** data-dependent steps, such as counting the
  histogram windows. MPS always runs uncompiled.

```python
ivc.set_torch_compile(True)   # once, at startup
```

Compilation has a cost:

- **First call:** loading the compiler takes about 3 s in each new process.
- **Each new image shape or parameter set** compiles once more: 1–2 s, or
  0.1–0.3 s from inductor's on-disk cache.

So it pays off for many calls on images of the same size. At 1024x1024:

- **RTX A6000:** single-image scores take 0.5–0.8 ms instead of 0.7–2.9 ms,
  and `edge_density` / `laplacian` maps run 2–4x faster.
- **CPU:** `edge_density` and `laplacian` scores are about 10x faster (about
  1 ms) and their maps 2–6x; `entropy` and `delentropy` scores are 2–5x
  faster.
- **Entropy and delentropy maps** barely change, because their time goes into
  the window counting.

Results match the uncompiled ones to float32 rounding. After 8 different
image sizes for the same function and parameters, further new sizes run
uncompiled: the results are the same, with no more compile time. A one-time
`RuntimeWarning` then suggests `set_torch_compile(False)` or resizing the
images. Datasets with many image sizes are better off without compilation.

**JAX: an on-disk compile cache.** JAX compiles once per input shape, so the
first call for a new image size includes the compile time. To reuse compiled
kernels across runs, point JAX at an on-disk cache:

```bash
export JAX_COMPILATION_CACHE_DIR=~/.cache/jax
export JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0
```

## 6. Metric classes

`ivc.Entropy`, `ivc.EdgeDensity`, `ivc.Delentropy` and `ivc.Laplacian` hold
the metric's parameters, blur and backend. They're checked once, when the
object is created, which suits training loops. Use them like this:

- **Call the instance** for the score.
- **Call `get_map`** for the map.
- **Pass keyword arguments** to either one to change a parameter for that
  call only.

```python
metric = ivc.Entropy(bins=64, blur=1.0, backend="numpy")
metric(img)                   # score with bins=64
metric(img, bins=128)         # bins=128 for this call; metric is unchanged
metric.get_map(img, kernel_size=32, stride=16, method="sort")
```

## 7. Dataset statistics

`ivc.describe` scores a set of images and aggregates the results. The images
can be:

- a batch array or tensor `(N, ...)`, scored in one vectorized call
- any iterable of images; a generator is read lazily, so memory stays flat
- a `{name: image}` mapping, whose names become the keys of `per_image`

The metric is a score function, whose extra keyword arguments become its
parameters, or a metric instance:

```python
from pathlib import Path
from PIL import Image

paths = sorted(Path("data").rglob("*.png"))

stats = ivc.describe((Image.open(p) for p in paths), ivc.delentropy, blur=1.0, blur_ksize=3)
print(stats)        # delentropy over N images: mean=... std=... min=... median=... max=...
stats.mean, stats.std, stats.median, stats.per_image
stats.to_dict()     # JSON-serializable

stats = ivc.describe({p.name: Image.open(p) for p in paths[:100]}, ivc.Entropy(bins=128))
stats = ivc.describe(gpu_batch)                      # (N, C, H, W)
```

On the NumPy backend, images are scored in up to 8 threads by default
(`num_workers=`), with at most `2 * num_workers` images in memory at once.
NumPy releases the GIL in its heavy kernels, so this scales with CPU cores.

On PyTorch or JAX, images are scored one at a time, because those frameworks
parallelize on their own.

## 8. Command line

The CLI finds the files, then decodes and scores them in a thread pool (`-j`).
Only a few images are in memory at a time, so large datasets are fine.

```bash
# one image, with a summary of its local map
imgvibecheck profile photo.jpg --metric delentropy --kernel-size 32 --stride 16

# a dataset, aggregated, as JSON
imgvibecheck profile path/to/images/ --metric delentropy --blur 1.0 --blur-ksize 3 --format json

# metric parameters, glob patterns and per-image scores
imgvibecheck profile "data/**/*.png" -m entropy -p bins=128 --normalize --per-image

imgvibecheck metrics      # the metrics and their parameters
imgvibecheck backends     # which backends are installed
```

## 9. Performance

The timing table is in the [README](../README.md#performance). Every metric is
timed in the same five scenarios, on every backend and device, with the same
inputs and timing protocol (`src/benchmarks/suite.py`).

Reading the table:

- **A single image on the GPU** costs under 1 ms, and that time is mostly
  fixed per-call overhead. Pass batches (`global-batch8`) to spread it over
  more images.
- **JAX compiles once per input shape.** The suite warms up first, so compile
  time is not in the table.
- **Overlapping entropy maps on CPU are fastest on NumPy.** It uses the
  sliding-histogram (`slide`) algorithm. PyTorch and JAX have native versions
  of it, but they're slower on CPU, so `auto` doesn't pick them there.
- **Delentropy maps** keep a 2041x2041-bin histogram per window. They're the
  one case where a GPU pays off by a wide margin.
- **GPU timings vary** between runs.

Run the benchmarks yourself:

```bash
python src/benchmarks/bench.py                      # every metric, scenario and installed backend/device
python src/benchmarks/bench.py --metrics delentropy --targets numpy torch:mps   # e.g. on Apple silicon
python src/benchmarks/bench.py --methods            # also every explicit map method
python src/benchmarks/bench.py --json run.json      # save results with environment info
python src/benchmarks/bench.py --compare run.json   # ratio of each cell against a saved run
```

## 10. Development

```bash
pip install -e ".[dev,torch,jax]"
pytest                    # cross-backend parity tests; skipped for missing frameworks
ruff check . && ruff format --check .
```

### Code layout

```
src/imgvibecheck/
  api/            public functions and classes: scores.py (ivc.entropy, ...),
                  maps.py (ivc.maps.*), classes.py (ivc.Entropy, ...),
                  dataset.py (ivc.describe); argument validation lives here
  backends/
    numpy/        one module per metric (entropy.py, delentropy.py,
    torch/        edge_density.py, laplacian.py) plus shared histogram, mean
    jax/          and convert helpers; torch/ and jax/ mirror the same layout;
                  torch/compiled.py holds the opt-in torch.compile wrapper
  registry.py     metric implementations registered per backend
  utils.py        window geometry, the map-method cost model, entropy tables
  inputs.py       layout detection and framework dispatch
  cli.py          the `imgvibecheck` command
```

Each backend package registers its implementation of every metric the first
time it's loaded, and `api/` dispatches to them. A framework is imported only
when its backend is actually used.

### Speed tests

Speed tests are opt-in. They run the same checks for every metric, scenario
and installed backend/device. Their assertions are relative, so they hold on
any machine:

- doubling the image side costs at most 8x the time (linear scaling is 4x)
- a batch never costs more per image than single images
- `method="auto"` is within 1.5x of the fastest explicit map method
- with a baseline, no case is more than 1.3x slower than the saved run

```bash
pytest --speed                                      # 512x512 images, ~2 minutes
pytest --speed --speed-size 1024
python src/benchmarks/bench.py --size 512 512 --json baseline.json
pytest --speed --speed-baseline baseline.json       # also check for regressions
```

## Citation

If you find `imgvibecheck` useful, please cite
[KoalaGS](https://rdbch.github.io/koalags/):

```bibtex
@inproceedings{beche2026koalags,
  title     = {{KoalaGS}: Complexity-Aware Continuous Level of Detail for Gaussian Splatting},
  author    = {Beche, Radu and de Charette, Raoul},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026}
}
```
