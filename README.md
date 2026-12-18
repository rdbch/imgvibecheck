<div align="center">

<h1><img src="https://github.com/rdbch/imgvibecheck/raw/main/docs/assets/logo.png" alt="imgvibecheck logo" height="48" align="absmiddle"> imgvibecheck</h1>

[![Python](https://img.shields.io/badge/python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/backend-NumPy-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![PyTorch](https://img.shields.io/badge/backend-PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![JAX](https://img.shields.io/badge/backend-JAX-A8B9CC)](https://github.com/jax-ml/jax)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](https://github.com/rdbch/imgvibecheck/blob/main/LICENSE)

**Fast, framework-native image complexity metrics for NumPy, PyTorch and JAX.**

<img src="https://github.com/rdbch/imgvibecheck/raw/main/docs/assets/delentropy_paris.png" alt="A photo of Paris and its local delentropy map" width="100%">

</div>

`imgvibecheck` measures how visually complex an image is: one score per image, or a complexity map. Use it to profile and curate datasets from the command line, or to score images inside a training loop.

**This library is very fast!** It runs on GPUs, with JIT-compiled kernels. 

It currently supports four metrics: `entropy`, `edge_density`, `delentropy` and `laplacian`.

## Install

For GPU use, install the CUDA build of PyTorch or JAX first, by following their own instructions (for JAX: `pip install "jax[cuda12]"`). `imgvibecheck` uses whatever is installed and never imports a framework you don't use.

From pip:

```bash
pip install imgvibecheck            # NumPy only: needs just numpy and pillow
pip install "imgvibecheck[torch]"   # adds the PyTorch backend
pip install "imgvibecheck[jax]"     # adds the JAX backend
```

From source:

```bash
git clone https://github.com/rdbch/imgvibecheck.git
cd imgvibecheck
pip install -e .
```

## Quick start

```python
from PIL import Image
import imgvibecheck as ivc

img = Image.open("photo.jpg")           # or a NumPy array, torch tensor or jax array

ivc.entropy(img)                        # one score: a float
ivc.maps.entropy(img, kernel_size=32)   # a map over 32x32 windows: (H', W') array
```

Pass a batch and you get one score per image, in the same framework and on the same device:

```python
import torch

batch = torch.rand(8, 3, 256, 256, device="cuda")   # (N, C, H, W), floats in [0, 1]
ivc.delentropy(batch)                               # torch.Tensor of shape (8,), on the GPU
```

Or profile a folder of images from the command line:

```bash
imgvibecheck profile path/to/images/ --metric delentropy
```

## Performance

Milliseconds per 1024x1024 RGB uint8 image (`method="auto"`, median of at least 3 runs after warm-up). Every column was measured with the current implementation on one machine:

- **CPU columns:** an Intel Core i9-7900X (10 cores, 20 threads) 👴
- **GPU columns:** an NVIDIA RTX A6000 (48 GB)
- **Versions:** NumPy 1.26, PyTorch 2.11 CUDA 12.8, JAX 0.7.1 CUDA 12

| Scenario | What is timed |
|---|---|
| `global` | one score for one image |
| `global-batch8` | scores for a batch of 8 images (time per image) |
| `map-sparse` | map with `kernel_size=32, stride=16` |
| `map-overlap` | map with `kernel_size=32, stride=4` |
| `map-dense` | full-resolution map with `kernel_size=15, stride=1, padding="same"` |

| Metric | Scenario | NumPy CPU<br>[ms] | PyTorch CPU<br>[ms] | JAX CPU<br>[ms] | PyTorch GPU<br>[ms] | JAX GPU<br>[ms] |
|---|---|---:|---:|---:|---:|---:|
| `entropy` | `global` | 2.52 | 3.90 | 2.05 | 1.61 | 0.95 |
|  | `global-batch8` | 2.46 | 7.59 | 2.76 | 0.84 | 0.37 |
|  | `map-sparse` | 19.9 | 21.0 | 15.6 | 7.35 | 4.03 |
|  | `map-overlap` | 172 | 283 | 213 | 32.9 | 22.9 |
|  | `map-dense` | 452 | 1425 | 1183 | 196 | 58.7 |
| `edge_density` | `global` | 11.8 | 9.58 | 2.39 | 4.03 | 0.84 |
|  | `global-batch8` | 14.5 | 14.2 | 6.24 | 0.70 | 0.24 |
|  | `map-sparse` | 16.7 | 9.47 | 2.49 | 2.52 | 1.12 |
|  | `map-overlap` | 17.5 | 11.3 | 8.05 | 2.85 | 1.17 |
|  | `map-dense` | 39.1 | 21.5 | 16.8 | 1.44 | 1.08 |
| `delentropy` | `global` | 39.4 | 29.9 | 11.5 | 3.47 | 0.84 |
|  | `global-batch8` | 40.2 | 32.4 | 12.0 | 1.26 | 0.28 |
|  | `map-sparse` | 103 | 66.7 | 130 | 9.58 | 3.31 |
|  | `map-overlap` | 984 | 741 | 1967 | 70.8 | 18.7 |
|  | `map-dense` | 3125 | 2617 | 5962 | 222 | 60.4 |
| `laplacian` | `global` | 11.8 | 9.08 | 3.34 | 1.71 | 0.89 |
|  | `global-batch8` | 13.9 | 11.4 | 6.67 | 0.35 | 0.10 |
|  | `map-sparse` | 17.6 | 8.42 | 3.36 | 2.88 | 1.20 |
|  | `map-overlap` | 20.6 | 13.1 | 12.4 | 1.96 | 1.19 |
|  | `map-dense` | 66.3 | 29.2 | 31.3 | 2.75 | 2.56 |


## Learn more

[**Getting started**](https://github.com/rdbch/imgvibecheck/blob/main/docs/getting-started.md) covers more about:
- the metrics and what each one measures
- complexity maps
- backends, devices, and `torch.compile`
- how to implement your own complexity metric
- dataset statistics
- the full CLI
- development setup

## Citation

`imgvibecheck` was developed alongside [KoalaGS](https://rdbch.github.io/koalags/). If you find it useful, please cite:

```bibtex
@inproceedings{beche2026koalags,
  title     = {{KoalaGS}: Complexity-Aware Continuous Level of Detail for Gaussian Splatting},
  author    = {Beche, Radu and de Charette, Raoul},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026}
}
```

## License

Released under the [Apache License 2.0](https://github.com/rdbch/imgvibecheck/blob/main/LICENSE).
