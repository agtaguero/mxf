"""Run paired evaluations in the isolated native and MotrixSim environments."""

import argparse
from datetime import datetime, timezone
from importlib import import_module
import json
from pathlib import Path
import sys

from .paths import ROOT
from .resources import BENCHMARKS


def main(argv=None):
    parser = argparse.ArgumentParser(prog="mxf", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    compare = commands.add_parser("compare", help="Run a paired case")
    benchmarks = compare.add_subparsers(dest="benchmark", required=True)
    for name in BENCHMARKS:
        sub = benchmarks.add_parser(name)
        sub.add_argument(
            "--output",
            type=Path,
            help="New output directory, default runs/<benchmark>-<time>",
        )
        driver = import_module(f"mxf.benchmarks.{name}.run")
        driver.configure(sub)
        sub.set_defaults(execute=driver.execute)
    from . import protocol

    protocol.configure(commands.add_parser("protocol", help="Run the benchmark's official policy evaluation"))
    args = parser.parse_args(argv)
    if args.command == "protocol":
        return protocol.main(args, parser)
    if args.benchmark == "robodojo":
        from .runtime.memory import ensure_budget

        ensure_budget("episode")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    folder = (args.output or ROOT / "runs" / f"{args.benchmark}-{stamp}").resolve()
    folder.mkdir(exist_ok=False, parents=True)
    report = args.execute(args, folder)
    payload = {"benchmark": args.benchmark, "mode": args.mode, **report}
    (folder / "comparison.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n"
    )
    print(folder / "comparison.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
