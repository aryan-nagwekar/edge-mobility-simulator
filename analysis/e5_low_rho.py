"""Compare average and discounted costs and measure direction persistence on SF paths."""
from collections import Counter
import json
from pathlib import Path

import numpy as np
import pandas as pd

from edgesim.costs import CostModel
from edgesim.mdp import value_iteration
from edgesim.topology import load_npz
from .e5_batched import STRATEGIES, myopic_table, play
from .e5_revised import interval

ROOT = Path("results/E5_revision")


def persistence(bundle):
    """Measure ±45° continuation for successive moves and compare with P_train."""
    bundle = Path(bundle)
    topology = load_npz(str(bundle / "topology.npz"))
    coordinates = topology.aps
    P = np.load(bundle / "P_train.npy")
    observed, context = 0, Counter()
    with (bundle / "sessions_test.jsonl").open() as stream:
        for entry in stream:
            aps = np.asarray(json.loads(entry)["aps"])
            if len(aps) < 60:
                continue
            step = np.diff(coordinates[aps], axis=0)
            active = np.any(step[:-1] != 0, axis=1) & np.any(step[1:] != 0, axis=1)
            previous, following = step[:-1][active], step[1:][active]
            dot = (previous * following).sum(axis=1)
            denominator = np.linalg.norm(previous, axis=1) * np.linalg.norm(following, axis=1)
            observed += int(np.count_nonzero(dot >= np.sqrt(0.5) * denominator - 1e-12))
            primitive = previous // np.gcd(np.abs(previous[:, 0]), np.abs(previous[:, 1]))[:, None]
            context.update(zip(aps[1:-1][active], primitive[:, 0], primitive[:, 1]))
    expected = 0.0
    for (current, dr, dc), count in context.items():
        direction = np.array([dr, dc])
        outgoing = coordinates - coordinates[current]
        denominator = np.linalg.norm(outgoing, axis=1) * np.linalg.norm(direction)
        eligible = (denominator > 0) & ((outgoing @ direction) >= np.sqrt(0.5) * denominator - 1e-12)
        expected += count * (P[current, eligible].sum() / (1 - P[current, current]))
    total = sum(context.values())
    return dict(eligible_pairs=total, observed_continuations=observed,
                observed_probability=observed/total, markov_probability=expected/total,
                definition="Adjacent non-stationary steps within 45 degrees; all slots of eligible T>=60 test sessions")


def main():
    """Save strategy scores, paired gaps and direction persistence for the held-out sample."""
    scores, gaps = [], []
    with np.load(ROOT / "cohorts/T60_test_K1.npz") as cohort:
        paths = cohort["paths"]
        groups = np.unique(cohort["cabs"][:, 0], return_inverse=True)[1]
    for sites in (8, 16, 32):
        bundle = Path(f"data/processed/sf_map_m{sites}")
        topology = load_npz(str(bundle / "topology.npz"))
        P = np.load(bundle / "P_train.npy")
        for rho in (0, 0.5, 1):
            price = CostModel(beta_fixed=rho)
            tx, migration = price.transmission(topology), price.migration(topology)
            myopic = myopic_table(P, tx, migration)
            for planner_gamma in (0.9, 0.99):
                solution = value_iteration(P, tx, migration, gamma=planner_gamma)
                for score_gamma in (None, 0.9):
                    normalized = np.ones(len(paths)).sum() if score_gamma is None else np.sum(
                        score_gamma ** np.arange(len(paths)))
                    context = dict(M=sites, rho=rho, K=1, T=60, split="test",
                                   planner_gamma=planner_gamma, score_gamma=score_gamma,
                                   units=("cost units per player per slot" if score_gamma is None else
                                          "cost units per player per discounted slot"))
                    results = {strategy: play(paths, topology, tx, migration, 0, strategy,
                                             solution, myopic, discount=score_gamma)[:, 3]
                               for strategy in STRATEGIES}
                    for strategy, values in results.items():
                        scores.append(dict(context, strategy=strategy, discounted_weight_sum=normalized,
                                           **interval(values, groups)))
                    values = results["MDP-single"] - results["Always"]
                    gaps.append(dict(context, contrast="MDP-single−Always", **interval(values, groups)))
    pd.DataFrame(scores).to_csv(ROOT / "low_rho_strategy_scores.csv", index=False)
    pd.DataFrame(gaps).to_csv(ROOT / "low_rho_discounted_gaps.csv", index=False)
    direction = persistence("data/processed/sf_map_m16")
    (ROOT / "direction_persistence.json").write_text(json.dumps(direction, indent=2) + "\n")
    print(json.dumps(direction))
    print(pd.DataFrame(gaps).pivot(index=["M","rho"],columns=["planner_gamma","score_gamma"],
                                   values="mean").round(5).to_string())


if __name__ == "__main__":
    main()
