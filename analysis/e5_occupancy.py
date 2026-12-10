"""Measure co-location on the highlighted SF held-out cohort."""
import json
from pathlib import Path

import numpy as np

from edgesim.costs import CostModel
from edgesim.mdp import value_iteration
from edgesim.topology import load_npz
from .e5_batched import STRATEGIES, myopic_table, play, random_orders


def main():
    """Write slot-level occupancy summaries for M=16, K=8, T=60, rho=2, sigma=0.5."""
    root = Path("results/E5_revision")
    bundle = Path("data/processed/sf_map_m16")
    topology = load_npz(str(bundle / "topology.npz"))
    transition = np.load(bundle / "P_train.npy")
    cost = CostModel(beta_fixed=2)
    tx, migration = cost.transmission(topology), cost.migration(topology)
    solution = value_iteration(transition, tx, migration)
    myopic = myopic_table(transition, tx, migration)
    with np.load(root / "cohorts/T60_test_K8.npz") as data:
        paths = data["paths"]
    rows = {}
    for strategy in STRATEGIES:
        peak = np.empty(paths.shape[:2], dtype=int)
        orders = (random_orders(2, 0.5, 16, 8, 60, "test", paths.shape[1])
                  if strategy == "MDP-Random" else None)
        play(paths, topology, tx, migration, 0.5, strategy, solution, myopic,
             orders, peak_by_slot=peak)
        rows[strategy] = dict(mean_peak_players_per_edge=float(peak.mean()),
                              fully_colocated_slot_fraction=float((peak == 8).mean()))
    (root / "uncapped_occupancy.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
