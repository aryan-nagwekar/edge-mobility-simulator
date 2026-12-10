"""Size and materialize reproducible benchmark sweep grids."""
import argparse
import json
import math
from pathlib import Path


def resize(template, runs):
    """Return the same benchmark configuration with at least the given number of runs."""
    count = len(template["grid"]["strategy"])
    spec = dict(template)
    spec["grid"] = dict(template["grid"], seed=list(range(math.ceil(runs / count))))
    return spec


def main(argv=None):
    """Generate a fixed-size sweep or calibrate B1 from two Amarel E=1 pilots."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--runs", type=int)
    parser.add_argument("--pilot", nargs=2)
    parser.add_argument("--target-s", type=float, default=1800)
    args = parser.parse_args(argv)
    runs = args.runs
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    if args.pilot:
        a, b = sorted((json.loads(Path(path).read_text()) for path in args.pilot),
                      key=lambda row: row["n_runs"])
        if any(row["E"] != 1 or row["mode"] != "pilot" for row in (a, b)):
            parser.error("use two E=1 pilot manifests from the same benchmark cluster")
        if (a.get("platform"), a.get("physical_cores")) != (b.get("platform"), b.get("physical_cores")):
            parser.error("use pilots from the same hardware and benchmark platform")
        difference = b["n_runs"] - a["n_runs"]
        if difference <= 0:
            parser.error("pilot workloads must differ in size")
        slope = (b["wall_s"] - a["wall_s"]) / difference
        if slope <= 0 or not 1200 <= args.target_s <= 2400:
            parser.error("pilot wall time must increase and the target must be 20–40 min")
        startup = max(0, a["wall_s"] - slope * a["n_runs"])
        runs = math.ceil((args.target_s - startup) / slope)
        if runs < b["n_runs"]:
            parser.error("target should exceed the larger pilot workload")
        evidence = dict(platform=a.get("platform"), physical_cores=a.get("physical_cores"),
                        pilots=[a, b], slope_s_per_run=slope, startup_s=startup,
                        target_s=args.target_s, predicted_n_runs=runs)
        output.with_suffix(".calibration.json").write_text(json.dumps(evidence, indent=2) + "\n")
        print(json.dumps(evidence, sort_keys=True))
    if not runs or runs < 1:
        parser.error("provide a positive run count or two pilot manifests")
    spec = resize(json.loads(Path(args.template).read_text()), runs)
    output.write_text(json.dumps(spec, indent=2) + "\n")


if __name__ == "__main__":
    main()
