"""Run the standardized speed suite (see ``suite.py``) and print one uniform table.

python src/benchmarks/bench.py                            # everything installed, 1024x1024
python src/benchmarks/bench.py --metrics delentropy --targets numpy torch:mps
python src/benchmarks/bench.py --methods                  # also every explicit map method
python src/benchmarks/bench.py --json results.json        # save, with environment info
python src/benchmarks/bench.py --compare results.json     # ratios against a saved run
python src/benchmarks/bench.py --targets torch:cuda --torch-compile   # torch backend through torch.compile
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from suite import SCENARIOS, available_targets, methods_for, run_case, scenario, to_json

import imgvibecheck as ivc


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--size", type=int, nargs=2, default=[1024, 1024], metavar=("H", "W"))
    ap.add_argument("--metrics", nargs="+", default=ivc.list_metrics())
    ap.add_argument("--scenarios", nargs="+", default=[s.name for s in SCENARIOS], choices=[s.name for s in SCENARIOS])
    ap.add_argument("--targets", nargs="+", default=None, help="backend[:device], default: all installed")
    ap.add_argument("--methods", action="store_true", help="also time every explicit map method")
    ap.add_argument("--budget", type=float, default=1.0, help="seconds of timed runs per cell (min 3 runs)")
    ap.add_argument("--json", type=Path, default=None, help="write results to this file")
    ap.add_argument("--compare", type=Path, default=None, help="show ratios against a saved --json run")
    ap.add_argument("--torch-compile", action="store_true", help="ivc.set_torch_compile(True); compile is in warm-up")
    args = ap.parse_args()
    if args.torch_compile:
        ivc.set_torch_compile(True)

    targets = args.targets or available_targets()
    size = tuple(args.size)
    baseline = json.loads(args.compare.read_text())["results"] if args.compare else {}

    compiled = " · torch.compile" if args.torch_compile else ""
    print(
        f"{size[0]}x{size[1]} RGB uint8 · ms per image, median of >=3 runs in {args.budget:g}s · auto method{compiled}"
    )
    if baseline:
        print(f"ratio = this run / {args.compare} (<1 is faster)")
    width = 16 if baseline else 10
    header = f"{'metric':<14}{'scenario':<22}" + "".join(f"{t:>{width}}" for t in targets)
    print("\n" + header + "\n" + "-" * len(header))

    results = []
    for metric in args.metrics:
        for name in args.scenarios:
            sc = scenario(name)
            for method in ("auto", *(methods_for(metric, sc) if args.methods else ())):
                label = name if method == "auto" else f"  [{method}]"
                row = f"{metric if method == 'auto' and name == args.scenarios[0] else '':<14}{label:<22}"
                for target in targets:
                    try:
                        r = run_case(metric, sc, target, method, size, args.budget)
                    except Exception as e:  # noqa: BLE001
                        row += f"{type(e).__name__:>{width}}"
                        continue
                    results.append(r)
                    cell = f"{r.timing.median_ms:.2f}"
                    old = baseline.get(r.key)
                    if old:
                        cell += f" ({r.timing.median_ms / old['timing']['median_ms']:.2f}x)"
                    row += f"{cell:>{width}}"
                print(row, flush=True)

    if args.json:
        config = {"size": list(size), "budget_s": args.budget, "targets": targets, "metrics": args.metrics}
        config["torch_compile"] = args.torch_compile
        args.json.write_text(json.dumps(to_json(results, config), indent=2))
        print(f"\nwrote {len(results)} results to {args.json}")


if __name__ == "__main__":
    main()
