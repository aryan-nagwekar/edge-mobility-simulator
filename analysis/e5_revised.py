"""Evaluate the balanced SF cohorts and report paired placement-policy costs."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from edgesim.costs import CostModel
from edgesim.mdp import value_iteration
from edgesim.topology import load_npz
from .e5_batched import METRICS, STRATEGIES, evaluate, myopic_table

PAIRINGS = (("MDP-MMLF", "MDP-Random"), ("MDP-MMLF", "MDP-single"), ("MDP-single", "Always"))
SIGMAS = (0, 0.25, 0.5, 1, 2)
COST_UNITS = "cost units per player per slot"
UNITS = dict.fromkeys(METRICS, COST_UNITS)
UNITS.update(migrations="migrations per player per episode", latency="ms per player-slot")


@lru_cache(maxsize=None)
def critical(df):
    return t.ppf(0.975, df)


def interval(values, cab_groups=None):
    """Calculate a 95% t interval, clustering repeated single-player sessions by cab."""
    n = len(values)
    estimate = float(np.mean(values))
    if cab_groups is None:
        se = np.std(values, ddof=1) / np.sqrt(n)
        df = n - 1
    else:
        residuals = np.bincount(cab_groups, weights=values - estimate)
        groups = len(residuals)
        se = np.sqrt((groups / (groups - 1)) * np.dot(residuals, residuals)) / n
        df = groups - 1
    precision = float(critical(df) * se)
    return dict(n=n, mean=estimate, se=float(se), df=df,
                lower=estimate - precision, upper=estimate + precision)


def _job(site_count, ratios, cohorts_dir, hard_cap=None):
    bundle = Path(f"data/processed/sf_map_m{site_count}")
    topology = load_npz(str(bundle / "topology.npz"))
    P = np.load(bundle / "P_train.npy")
    cohorts = {}
    for horizon in (30, 60):
        for split in ("train", "test"):
            for players in ((1, 2, 4, 8) if hard_cap is None else (2, 4, 8)):
                with np.load(Path(cohorts_dir) / f"T{horizon}_{split}_K{players}.npz") as data:
                    groups = np.unique(data["cabs"][:, 0], return_inverse=True)[1] if players == 1 else None
                    cohorts[horizon, split, players] = data["paths"], groups
    breakdown, paired, sensitivity = [], [], []
    for rho in ratios:
        price = CostModel(beta_fixed=rho)
        tx, migration = price.transmission(topology), price.migration(topology)
        solved = tx, migration, value_iteration(P, tx, migration), myopic_table(P, tx, migration)
        for (horizon, split, players), (paths, cab_groups) in cohorts.items():
            condition = dict(M=site_count, K=players, rho=rho, T=horizon, split=split)
            if hard_cap is not None:
                condition.update(cap=hard_cap, cap_mode="hard", sync_mode="world_mean")
            base = evaluate(paths, topology, P, rho, 0.5, split, solved=solved, hard_cap=hard_cap)
            for strategy, values in base.items():
                for column, metric in enumerate(METRICS):
                    breakdown.append(dict(condition, strategy=strategy, metric=metric, units=UNITS[metric],
                                          **interval(values[:, column], cab_groups)))
            for left, right in PAIRINGS:
                diff = base[left][:, 3] - base[right][:, 3]
                estimate = interval(diff, cab_groups)
                conclusion = ("no significant difference" if estimate["lower"] <= 0 <= estimate["upper"]
                              else (f"{left} lower" if estimate["upper"] < 0 else f"{right} lower"))
                paired.append(dict(condition, contrast=f"{left}−{right}", units=COST_UNITS,
                                   conclusion=conclusion, **estimate))
            if players > 1:
                for sigma in SIGMAS:
                    outcomes = base if sigma == 0.5 else evaluate(
                        paths, topology, P, rho, sigma, split, ("MDP-single", "MDP-MMLF"), solved, hard_cap)
                    single, mmlf = (outcomes[name][:, 3].mean() for name in ("MDP-single", "MDP-MMLF"))
                    sensitivity.append(dict(condition, sigma=sigma, units=COST_UNITS, n=paths.shape[1],
                                            mdp_single=single, mmlf=mmlf, ratio=single / mmlf))
    return breakdown, paired, sensitivity


def run(output, workers, cohorts=None, hard_cap=None):
    """Write full revised E5 breakdown, paired contrasts and sigma sensitivity CSVs."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    cohorts = output / "cohorts" if cohorts is None else Path(cohorts)
    spec = json.loads(Path("experiments/E5.json").read_text())
    ratios = spec["grid"]["rho"]
    grouped = [ratios[i:i+3] for i in range(0, len(ratios), 3)]
    records = [[], [], []]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(_job, m, subset, cohorts, hard_cap): (m, subset)
                for m in (8, 16, 32) for subset in grouped}
        for future in as_completed(jobs):
            for result, batch in zip(records, future.result()):
                result.extend(batch)
            print(f"Completed M and rho batch {jobs[future]}", flush=True)
    for name, rows in zip(("breakdown", "paired_differences", "sigma_sensitivity"), records):
        frame = pd.DataFrame(rows)
        frame = frame.sort_values(["T", "M", "K", "rho", "split"])
        frame.to_csv(output / f"{name}.csv", index=False)
        if name == "paired_differences" and hard_cap is None:
            low = frame[frame.K.eq(1) & frame.rho.le(1) & frame.contrast.eq("MDP-single−Always")]
            low.to_csv(output / "low_rho_always_comparison.csv", index=False)
        print(f"{name}: {len(frame):,} rows", flush=True)


def main():
    """Run the complete E5 revision locally on the frozen cohorts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="results/E5_revision")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--cohorts")
    parser.add_argument("--hard-cap", type=int)
    args = parser.parse_args()
    run(args.out, args.workers, args.cohorts, args.hard_cap)


if __name__ == "__main__":
    main()
