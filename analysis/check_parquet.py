"""Verify a Spark result directory against its serial configuration and resume metadata."""
import argparse
import json
from pathlib import Path

import numpy as np

from edgesim.config import expand_experiment
from edgesim.simulate import run_episode
from .load import load_results


def check(output, experiment, meta_dir, expect_resume=False):
    """Check unique runs and compare the deterministic fields with serial execution."""
    spec = json.loads(Path(experiment).read_text())
    configs = {config.config_id: config for config in expand_experiment(spec)}
    actual = load_results(output)
    assert set(actual.config_id) == set(configs), "missing, duplicate or unexpected config IDs"
    for row in actual.to_dict("records"):
        expected = run_episode(configs[row["config_id"]])
        assert expected["status"] == "ok", expected["error"]
        for key, value in expected.items():
            if key in {"host", "spark_partition", "sim_time_s", "solver_time_s"} or value is None:
                continue
            if isinstance(value, float):
                np.testing.assert_allclose(row[key], value, atol=1e-10, rtol=1e-12)
            else:
                assert row[key] == value, (row["config_id"], key, row[key], value)
    metadata = [json.loads(path.read_text()) for path in Path(meta_dir).glob("*.json")]
    assert metadata and sum(run["written"] for run in metadata) == len(actual)
    if expect_resume:
        assert any(run["expanded"] == len(actual) and run["written"] == 0 for run in metadata)
    print(f"{len(actual)} unique Spark rows match serial; "
          f"resume appended {min(run['written'] for run in metadata)} rows" if expect_resume
          else f"{len(actual)} unique Spark rows match serial")


def main():
    """Verify an output directory from the Docker submit wrapper."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--meta-dir", required=True)
    parser.add_argument("--expect-resume", action="store_true")
    args = parser.parse_args()
    check(args.output, args.experiment, args.meta_dir, args.expect_resume)


if __name__ == "__main__":
    main()
