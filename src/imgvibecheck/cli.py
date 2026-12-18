"""Command line interface: ``imgvibecheck profile|metrics|backends``."""

from __future__ import annotations

import argparse
import ast
import glob
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

IMAGE_EXTENSIONS = frozenset(
    {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".tif", ".tiff", ".webp", ".ppm", ".pgm", ".pbm", ".jp2", ".tga"}
)


def read_image(path: str) -> np.ndarray:
    """Decode an image file to grayscale, honoring EXIF orientation."""
    from PIL import Image, ImageOps

    from .inputs import pil_to_numpy

    with Image.open(path) as img:
        return pil_to_numpy(ImageOps.exif_transpose(img))


def collect_files(source: str, recursive: bool = False) -> list[str]:
    """Expand a directory, glob pattern or single file into a sorted list of image paths."""
    p = Path(source)
    if p.is_dir():
        it = p.rglob("*") if recursive else p.iterdir()
        return sorted(str(f) for f in it if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS)
    if set("*?[") & set(source):
        return sorted(glob.glob(source, recursive=True))
    if p.is_file():
        return [source]
    raise FileNotFoundError(f"no such file, directory or pattern: {source!r}")


def _parse_param(text: str) -> tuple[str, Any]:
    if "=" not in text:
        raise argparse.ArgumentTypeError(f"expected KEY=VALUE, got {text!r}")
    key, raw = text.split("=", 1)
    try:
        value = ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        value = raw
    return key.strip(), value


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="imgvibecheck", description="Image complexity metrics.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("profile", help="score an image or aggregate a set of images")
    p.add_argument("source", help="image file, directory or glob pattern")
    p.add_argument("-m", "--metric", default="entropy")
    p.add_argument("-b", "--backend", default="auto")
    p.add_argument("--device", default=None)
    p.add_argument(
        "-p",
        "--param",
        action="append",
        type=_parse_param,
        default=[],
        metavar="KEY=VALUE",
        help="metric parameter, e.g. -p bins=128 (repeatable)",
    )
    p.add_argument("--normalize", action="store_true", help="scale scores to [0, 1]")
    p.add_argument("--blur", type=float, default=None, metavar="SIGMA", help="Gaussian pre-blur sigma")
    p.add_argument("--blur-ksize", type=int, default=None, help="odd blur kernel size (default: 2*ceil(3*sigma)+1)")
    p.add_argument(
        "-k", "--kernel-size", type=int, default=None, help="also compute a local complexity map (single image only)"
    )
    p.add_argument("-s", "--stride", type=int, default=None)
    p.add_argument("--padding", choices=("valid", "same"), default="valid")
    p.add_argument("-r", "--recursive", action="store_true", help="recurse into subdirectories")
    p.add_argument("-j", "--workers", type=int, default=None, help="threads that decode and score images")
    p.add_argument("--per-image", action="store_true", help="list every image's score (text format)")
    p.add_argument("-f", "--format", choices=("text", "json"), default="text")

    sub.add_parser("metrics", help="list available metrics")
    sub.add_parser("backends", help="list installed backends")
    return parser


def _profile(args) -> dict[str, Any]:
    from .api.classes import CLASSES

    if args.metric not in CLASSES:
        raise ValueError(f"unknown metric {args.metric!r}; choose from {sorted(CLASSES)}")
    params = dict(args.param)
    if args.normalize:
        params["normalize"] = True
    analyzer = CLASSES[args.metric](
        backend=args.backend, device=args.device, blur=args.blur, blur_ksize=args.blur_ksize, **params
    )

    if os.path.isfile(args.source):
        image = read_image(args.source)
        out: dict[str, Any] = {
            "path": args.source,
            "metric": analyzer.name,
            "params": dict(analyzer.params),
            "blur": None if analyzer.blur is None else {"sigma": analyzer.blur[0], "ksize": analyzer.blur[1]},
            "score": float(analyzer(image)),
        }
        if args.kernel_size:
            cmap = np.asarray(
                analyzer.get_map(image, kernel_size=args.kernel_size, stride=args.stride, padding=args.padding)
            )
            out["map"] = {
                "kernel_size": args.kernel_size,
                "stride": args.stride or max(1, args.kernel_size // 2),
                "shape": list(cmap.shape),
                "mean": float(cmap.mean()),
                "std": float(cmap.std()),
                "min": float(cmap.min()),
                "max": float(cmap.max()),
            }
        return out
    if args.kernel_size:
        raise SystemExit("error: --kernel-size is only supported for a single image")
    from .api.dataset import score_items, summarize

    paths = collect_files(args.source, recursive=args.recursive)
    if not paths:
        raise ValueError(f"no images found in {args.source!r}")
    # every worker decodes and scores its image: decoding parallelizes on any backend
    workers = args.workers or min(8, os.cpu_count() or 1)
    scores = score_items(analyzer, ((p, p) for p in paths), workers, load=read_image)
    return summarize(analyzer, scores).to_dict()


def _print_text(result: dict[str, Any], per_image: bool) -> None:
    if "score" in result:
        print(f"{result['path']}: {result['metric']} = {result['score']:.4f}")
        if "map" in result:
            m = result["map"]
            print(
                f"  map {m['shape'][0]}x{m['shape'][1]} (k={m['kernel_size']}, s={m['stride']}): "
                f"mean={m['mean']:.4f} std={m['std']:.4f} min={m['min']:.4f} max={m['max']:.4f}"
            )
        return
    print(f"{result['metric']} over {result['count']} images")
    for key in ("mean", "std", "min", "median", "max"):
        print(f"  {key:<7}{result[key]:.4f}")
    if per_image:
        width = max(len(k) for k in result["per_image"])
        for path, score in result["per_image"].items():
            print(f"  {path:<{width}}  {score:.4f}")


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    if args.command == "metrics":
        from .api.classes import CLASSES

        for name, cls in CLASSES.items():
            print(f"{name:<14}{cls.description}  {cls().params}")
        return 0

    if args.command == "backends":
        from .backends import available_backends, list_backends

        available = set(available_backends())
        for name in list_backends():
            print(f"{name:<8}{'installed' if name in available else 'not installed'}")
        return 0

    try:
        result = _profile(args)
    except (ValueError, TypeError, OSError, ImportError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if args.format == "json":
        print(json.dumps(result, indent=2))
    else:
        _print_text(result, args.per_image)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
