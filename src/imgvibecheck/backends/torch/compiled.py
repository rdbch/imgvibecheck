"""Opt-in ``torch.compile`` of the pure tensor pipelines (``imgvibecheck.set_torch_compile``).

``compiled(fn, device, **static)`` returns ``fn`` with ``static`` bound, compiled when the flag is
on and ``device`` supports it. Every (function, device, static arguments, input shapes and dtypes)
gets its own static-shape compiled copy of ``fn``, created on first use: a copy of the function
with a fresh code object, so dynamo never sees a parameter or shape change, never recompiles and
never falls back to automatic dynamic shapes (or to eager at its recompile limit). After
``MAX_SHAPES`` different input shapes for one parameter set, further new shapes run eagerly
(results unchanged, no more compiles) and a one-time warning suggests turning the flag off:
compiling every size of a dataset with varied image sizes costs more than it saves.
Data-dependent control flow stays outside, in the eager callers.
"""

from __future__ import annotations

import functools
import hashlib
import types
import warnings
from typing import Any, Callable

import torch

from ... import backends

MODE: str | None = (
    None  # torch.compile mode: the default; "reduce-overhead" and "max-autotune-no-cudagraphs" measured no faster
)
# emulate_precision_casts: no FMA contraction in Triton kernels (inductor's C++ already compiles with
#   -ffp-contract=off); a fused multiply-add can flip the rounding of a blurred uint8 pixel to another bin.
# comprehensive_padding off: with it, torch 2.11 inductor allocated a padded (N, Hp, Wp) buffer unpadded but
#   viewed it with padded strides when handing it to avg_pool2d (wrong maps for every image but the first).
OPTIONS = {"emulate_precision_casts": True, "comprehensive_padding": False}
DEVICES = ("cuda", "cpu")  # MPS: compiled kernels are untested there, it stays eager
MAX_SHAPES = 8  # compiled copies per (function, device, parameters); new shapes beyond this run eagerly

_KERNELS: dict[tuple, _Kernel] = {}
_FAILED: dict[str, str] = {}  # device type -> error that disabled compilation on it
_WARNED_SHAPES = False  # the "too many image sizes" warning is shown once per process


def enabled(device: torch.device) -> bool:
    return backends.torch_compile_enabled() and device.type in DEVICES and device.type not in _FAILED


def compiled(fn: Callable[..., Any], device: torch.device, **static: Any) -> Callable[..., Any]:
    """``fn`` with ``static`` bound as keyword arguments; torch.compile'd if enabled for ``device``."""
    if not enabled(device):
        return functools.partial(fn, **static)
    key = (fn, str(device), tuple(sorted(static.items())))
    kernel = _KERNELS.get(key)
    if kernel is None:
        kernel = _KERNELS[key] = _Kernel(fn, device.type, static)
    return kernel


class _Kernel:
    """Compiled copies of one function for one device and parameter set, one per input signature."""

    def __init__(self, fn: Callable[..., Any], device_type: str, static: dict[str, Any]):
        self.fn, self.device_type, self.static = fn, device_type, static
        self.eager = functools.partial(fn, **static)
        self.copies: dict[tuple, Callable[..., Any]] = {}

    def _copy(self) -> Callable[..., Any]:
        # a fresh code object with its own name (dynamo keys its caches and profiles on the code object
        # and on file/line/name) and the static arguments as keyword defaults
        tag = hashlib.sha1(repr(sorted(self.static.items())).encode()).hexdigest()[:10]
        code = self.fn.__code__.replace(co_name=f"{self.fn.__name__}_{tag}")
        fn = self.fn
        clone = types.FunctionType(code, fn.__globals__, code.co_name, fn.__defaults__, fn.__closure__)
        clone.__kwdefaults__ = {**(fn.__kwdefaults__ or {}), **self.static}
        return torch.compile(clone, fullgraph=True, dynamic=False, mode=MODE, options=OPTIONS)

    def __call__(self, *args: torch.Tensor) -> Any:
        sig = tuple((tuple(a.shape), a.dtype) for a in args)
        run = self.copies.get(sig)
        if run is not None:
            return run(*args)
        if self.device_type in _FAILED:
            return self.eager(*args)
        if len(self.copies) >= MAX_SHAPES:
            _warn_too_many_shapes(self.fn.__name__)
            return self.eager(*args)
        run = self._copy()
        try:
            out = run(*args)  # first call for this signature: trace and compile
        except Exception as e:  # noqa: BLE001 - e.g. no C++ compiler or no triton: run eagerly from now on
            _FAILED[self.device_type] = f"{type(e).__name__}: {e}"
            first = str(e).splitlines()[0] if str(e) else ""
            warnings.warn(
                f"imgvibecheck: torch.compile failed on {self.device_type}, running eagerly there "
                f"({type(e).__name__}: {first})",
                RuntimeWarning,
                stacklevel=3,
            )
            return self.eager(*args)
        self.copies[sig] = run
        return out


def _warn_too_many_shapes(name: str) -> None:
    global _WARNED_SHAPES
    if _WARNED_SHAPES:
        return
    _WARNED_SHAPES = True
    warnings.warn(
        f"imgvibecheck: torch.compile has compiled {MAX_SHAPES} different input sizes for {name}; "
        "new sizes now run uncompiled (same results). For datasets with many image sizes, call "
        "imgvibecheck.set_torch_compile(False) or resize the images to a few fixed sizes.",
        RuntimeWarning,
        stacklevel=4,
    )
