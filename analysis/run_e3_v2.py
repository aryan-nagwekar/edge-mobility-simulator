"""Run the v2 E3 study and summarize feasible paired tests and actual overflow."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import itertools
import json
from pathlib import Path

import pandas as pd

from edgesim.config import expand_experiment
from .e3_capacity import SETTINGS, run_group
from .load import load_results, summarize


def main():
    """Run the complete E3 v2 grid, then write capacity comparisons by setting."""
    out = Path("results/v2/E3")
    out.mkdir(parents=True, exist_ok=True)
    source = json.loads(Path("experiments/E3_v2.json").read_text())
    key = lambda cfg: tuple(getattr(cfg, field) for field in SETTINGS + ["lambda_load"])
    configs = sorted(expand_experiment(source), key=key)
    groups = [list(group) for _, group in itertools.groupby(configs, key)]
    unique = {config.config_id for config in configs}
    assert len(unique) == len(configs)
    with ProcessPoolExecutor(max_workers=6) as pool, (out / "runs.jsonl").open("w") as stream:
        jobs = [pool.submit(run_group, group) for group in groups]
        for index, job in enumerate(as_completed(jobs), start=1):
            for row in job.result():
                if row["status"] != "ok":
                    raise ValueError(row["error"])
                if row["strategy"] != "Never" and row["max_players_per_edge"] > row["cap"]:
                    raise AssertionError(row)
                stream.write(json.dumps(row) + "\n")
            if index % 24 == 0:
                print(f"{index}/{len(groups)} scenarios complete", flush=True)
    rows = load_results(out / "runs.jsonl")
    assert set(rows.config_id) == unique
    rows = rows[rows.lambda_load.eq(2) & rows.n_players.isin([8, 16, 32]) &
                rows.sigma.isin([0.5, 2])].copy()
    peak = rows.groupby(SETTINGS + ["strategy"]).agg(
        n=("seed", "size"), peak_max_players_per_edge=("max_players_per_edge", "max"),
        mean_peak_players_per_edge=("max_players_per_edge", "mean"),
        overflow_rate=("overflow_rate", "mean"),
        mean_excess_players_per_slot=("overflow_players_per_slot", "mean")).reset_index()
    peak.to_csv(out / "peak_occupancy.csv", index=False)
    rows["cost"] = rows.cost_per_slot / rows.n_players
    wide = rows.pivot(index=SETTINGS + ["seed", "path_seed"], columns="strategy", values="cost")
    feasible = wide.dropna(subset=["MDP-MMLF", "MDP-Random", "MDP-single"])
    contrasts = []
    for baseline in ("MDP-Random", "MDP-single"):
        diff = (feasible["MDP-MMLF"] - feasible[baseline]).rename("difference").reset_index()
        summary = summarize(diff, SETTINGS, "difference")
        summary["contrast"] = f"MDP-MMLF−{baseline}"
        summary["units"] = "cost units per player per slot"
        summary["conclusion"] = ["no significant difference" if a <= 0 <= b
                                 else ("MDP-MMLF lower" if b < 0 else f"{baseline} lower")
                                 for a, b in zip(summary.lower, summary.upper)]
        contrasts.append(summary)
    pd.concat(contrasts).to_csv(out / "paired_cost.csv", index=False)
    exclusions = wide[wide["MDP-MMLF"].isna()].reset_index()[SETTINGS].drop_duplicates()
    exclusions["reason"] = "32 players exceed 16 edges × cap 1"
    exclusions.to_csv(out / "infeasible_settings.csv", index=False)
    print(f"{len(unique):,} runs; {len(exclusions)} infeasible scenarios evaluated for Never only")


if __name__ == "__main__":
    main()
