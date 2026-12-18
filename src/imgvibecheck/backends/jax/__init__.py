"""JAX backend (CPU, GPU, TPU): plain JAX code, heavy kernels jit-compiled. Registers itself and its metrics."""

from ... import registry
from . import delentropy, edge_density, entropy, laplacian
from .convert import NAME, blur, finalize, has_accelerator, is_native, prepare, to_numpy

registry.register_metric("entropy", NAME, score=entropy.score, get_map=entropy.get_map, histogram=True)
registry.register_metric("edge_density", NAME, score=edge_density.score, get_map=edge_density.get_map, histogram=False)
registry.register_metric("delentropy", NAME, score=delentropy.score, get_map=delentropy.get_map, histogram=True)
registry.register_metric("laplacian", NAME, score=laplacian.score, get_map=laplacian.get_map, histogram=False)

__all__ = ["NAME", "blur", "finalize", "has_accelerator", "is_native", "prepare", "to_numpy"]
