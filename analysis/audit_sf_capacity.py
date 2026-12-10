"""Audit hard-cap assignments on frozen San Francisco player groups."""
import csv
from pathlib import Path

import numpy as np

from analysis.e5_batched import STRATEGIES, play, random_orders
from edgesim.costs import CostModel
from edgesim.mdp import value_iteration
from edgesim.topology import load_npz


def episodes(paths, topology, transition, rho, sigma, cap, strategy):
    costs = CostModel(beta_fixed=rho)
    tx, migration = costs.transmission(topology), costs.migration(topology)
    solution = value_iteration(transition, tx, migration)
    myopic = migration[:, None, :] + (transition @ tx)[None, :, :]
    horizon, count, players = paths.shape
    orders = (random_orders(rho, sigma, topology.n_edges, players, horizon, "test", count, cap)
              if strategy == "MDP-Random" else None)
    placements = np.empty_like(paths)
    forced = np.zeros_like(paths, dtype=bool)
    values = play(paths, topology, tx, migration, sigma, strategy, solution, myopic,
                  orders, hard_cap=cap, placements_by_slot=placements, forced_by_slot=forced)
    return placements, forced, values


def main():
    """Verify non-binding equivalence and write per-strategy migration diagnostics."""
    bundle = Path("data/processed/sf_map_m16")
    topology = load_npz(str(bundle / "topology.npz"))
    transition = np.load(bundle / "P_train.npy")
    with np.load("results/E5_revision/cohorts/T60_test_K8.npz") as cohort:
        paths = cohort["paths"]
    reference = None
    for strategy in ("MDP-single", "MDP-MMLF", "MDP-Random"):
        placements, _, values = episodes(paths[:, :100], topology, transition, 2, 0, 8, strategy)
        if reference is None:
            reference = placements, values
        else:
            np.testing.assert_array_equal(placements, reference[0])
            np.testing.assert_array_equal(values, reference[1])
    print("PASS: 100 SF groups, sigma=0, cap=K. All three placements and costs identical.", flush=True)
    out = Path("results/capacity_audit")
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for cap in (1, 2):
        for sigma in (0, 0.5):
            for strategy in STRATEGIES:
                placements, forced, values = episodes(paths, topology, transition, 2, sigma, cap, strategy)
                moved = placements[1:] != placements[:-1]
                forced_count = int(np.count_nonzero(moved & forced[1:]))
                returns = np.zeros_like(moved)
                returns[1:] |= placements[2:] == placements[:-2]
                returns[2:] |= ((placements[3:] == placements[:-3]) &
                                (placements[1:-2] != placements[:-3]))
                rows.append(dict(M=16, K=8, T=60, rho=2, sigma=sigma, cap=cap,
                                 strategy=strategy, n_groups=paths.shape[1],
                                 migrations=int(moved.sum()), forced_migrations=forced_count,
                                 voluntary_migrations=int(moved.sum()) - forced_count,
                                 ping_pong_returns=int(np.count_nonzero(moved & returns)),
                                 mean_cost_per_player_slot=values[:, 3].mean()))
    with (out / "sf_migrations.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} SF migration diagnostic settings.", flush=True)


if __name__ == "__main__":
    main()
