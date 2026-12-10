"""Command-line entry points for individual runs and serial sweeps."""
import argparse
import json
import sys

from .config import expand_experiment
from .simulate import run_episode


def main(argv=None):
    """Read a JSON config or experiment and stream each result as one JSON line."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command")
    run = commands.add_parser("run")
    run.add_argument("--config", required=True)
    sweep = commands.add_parser("sweep")
    sweep.add_argument("--serial", required=True, metavar="EXPERIMENT")
    args = parser.parse_args(argv)
    if args.command is None:
        parser.error("select run or sweep")
    with open(args.config if args.command == "run" else args.serial, encoding="utf-8") as stream:
        spec = json.load(stream)
    configs = [spec] if args.command == "run" else expand_experiment(spec)
    failures = 0
    for config in configs:
        row = run_episode(config)
        print(json.dumps(row, sort_keys=True, allow_nan=False))
        failures += row["status"] == "error"
    return int(failures > 0)


if __name__ == "__main__":
    sys.exit(main())
