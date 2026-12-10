"""Run the focused load-on E3 audit and export paired costs and peak occupancy."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import itertools
import json
from pathlib import Path

import pandas as pd

from edgesim.config import expand_experiment
from edgesim.simulate import run_episode
from .load import summarize

STRATEGIES = ("Never", "Always", "Myopic", "MDP-single", "MDP-Random", "MDP-MMLF")
SETTINGS = ["topology", "n_players", "rho", "sigma", "cap"]
OUTPUT = Path("results/E3_capacity")


def run_group(configs):
    """Simulate all 30 paired seeds for every strategy in a scenario."""
    return [run_episode(config) for config in configs]


def main():
    """Run the agreed capacity subset and write run, contrast and occupancy files."""
    source = json.loads(Path("experiments/E3.json").read_text())
    source["cases"] = [{"n_players": [8, 16, 32], "sigma": [0.5, 2], "lambda_load": [2],
                        "cap": [1, 2], "strategy": list(STRATEGIES)}]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "experiment.json").write_text(json.dumps(source, indent=2) + "\n")
    key = lambda cfg: tuple(getattr(cfg, field) for field in SETTINGS)
    configs = sorted(expand_experiment(source), key=key)
    groups = [list(group) for _, group in itertools.groupby(configs, key)]
    with ProcessPoolExecutor(max_workers=6) as pool, (OUTPUT / "runs.jsonl").open("w") as stream:
        jobs = [pool.submit(run_group, group) for group in groups]
        for index, job in enumerate(as_completed(jobs), start=1):
            for row in job.result():
                if row["status"] != "ok":
                    raise ValueError(row["error"])
                stream.write(json.dumps(row) + "\n")
            if index % 12 == 0:
                print(f"{index}/{len(groups)} capacity settings complete", flush=True)
    rows = pd.read_json(OUTPUT / "runs.jsonl", lines=True, dtype={"config_id": str})
    assert len(rows) == len(configs) == rows.config_id.nunique()
    rows["cost_per_player_slot"] = rows.cost_per_slot / rows.n_players
    wide = rows.pivot(index=SETTINGS + ["seed", "path_seed"], columns="strategy",
                      values="cost_per_player_slot")
    if wide.isna().any(axis=None):
        raise ValueError("all strategies must share the same path")
    comparisons = []
    for reference in ("MDP-Random", "MDP-single"):
        values = (wide["MDP-MMLF"] - wide[reference]).rename("delta")
        summary = summarize(values.reset_index(), SETTINGS, "delta")
        summary["contrast"] = f"MDP-MMLF−{reference}"
        summary["units"] = "cost units per player per slot"
        summary["conclusion"] = ["no significant difference" if a <= 0 <= b
                                 else ("MDP-MMLF lower" if b < 0 else f"{reference} lower")
                                 for a, b in zip(summary.lower, summary.upper)]
        comparisons.append(summary)
    pd.concat(comparisons).to_csv(OUTPUT / "paired_cost.csv", index=False)
    peak = rows.groupby(SETTINGS + ["strategy"]).max_players_per_edge.agg(
        n="count", mean_episode_peak="mean", max_observed="max").reset_index()
    peak["units"] = "players per edge"
    peak.to_csv(OUTPUT / "peak_occupancy.csv", index=False)
    print(f"{len(rows):,} runs and {len(groups)} settings", flush=True)


if __name__ == "__main__":
    main()
