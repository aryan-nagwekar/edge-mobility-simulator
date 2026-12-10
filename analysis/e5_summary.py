"""Validate a complete E5 sweep and summarize costs and migrations by scenario."""
import argparse
import json
from pathlib import Path

import pandas as pd

from edgesim.config import expand_experiment
from .load import load_results, summarize


def summarize_e5(parquet, experiment, output):
    """Export t intervals over seeds for each topology, split, strategy and cost ratio."""
    spec = json.loads(Path(experiment).read_text())
    expected_ids = {config.config_id for config in expand_experiment(spec)}
    rows = load_results(parquet)
    if set(rows.config_id) != expected_ids:
        raise ValueError("Parquet config IDs do not match the full E5 experiment")
    conditions = ["n_edges", "trace_split", "n_players", "rho", "seed"]
    if not rows.groupby(conditions, observed=True).path_seed.nunique().eq(1).all():
        raise ValueError("strategy comparisons must share the same path seed")
    settings = conditions[:-1] + ["strategy"]
    metrics = ["cost_per_slot", "migrations_per_player", "mean_latency_ms"]
    summaries = []
    for metric in metrics:
        frame = summarize(rows, settings, metric)
        frame.insert(len(settings), "metric", metric)
        summaries.append(frame)
    result = pd.concat(summaries, ignore_index=True).sort_values(settings + ["metric"])
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(destination, index=False)
    return len(rows), len(result)


def main():
    """Validate Parquet E5 results and write the scenario summary CSV."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", required=True)
    parser.add_argument("--experiment", default="experiments/E5.json")
    parser.add_argument("--out", default="results/E5/summary.csv")
    args = parser.parse_args()
    count, summary = summarize_e5(args.parquet, args.experiment, args.out)
    print(f"{count:,} successful unique E5 runs. {summary:,} aggregate metric rows.")


if __name__ == "__main__":
    main()
