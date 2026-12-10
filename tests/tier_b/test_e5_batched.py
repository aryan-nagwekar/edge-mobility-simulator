"""Check batched E5 accounting against the individual simulator."""
import numpy as np

from analysis.e5_batched import STRATEGIES, myopic_table, play
from edgesim.config import RunConfig
from edgesim.costs import CostModel
from edgesim.mdp import value_iteration
from edgesim.mobility import ring_uniform
from edgesim.simulate import run_episode
from edgesim.topology import grid7


def test_batched_costs_match_normal_episodes_for_each_strategy():
    topology = grid7()
    P = ring_uniform(topology.n_aps).P
    rho, T = 2, 14
    for k, sigma in ((1, 0.5), (2, 0), (2, 0.5), (8, 2)):
        price = CostModel(beta_fixed=rho)
        tx, migration = price.transmission(topology), price.migration(topology)
        solve = value_iteration(P, tx, migration)
        myopic = myopic_table(P, tx, migration)
        for strategy in STRATEGIES:
            row = run_episode(RunConfig(strategy=strategy, mobility="ring_uniform", n_players=k,
                                        T=T, rho=rho, sigma=sigma, seed=4, per_slot=True))
            assert row["status"] == "ok", row["error"]
            paths = np.array([entry["aps"] for entry in row["trace"]])[:, None, :]
            orders = None
            if strategy == "MDP-Random":
                rng = np.random.RandomState(row["policy_seed"])
                orders = np.array([rng.permutation(k) for _ in range(T - 1)])[:, None, :]
            calculated = play(paths, topology, tx, migration, sigma, strategy, solve, myopic, orders)
            expected = [row[key] / (T * k) for key in
                        ("tx_cost", "mig_cost", "sync_cost", "total_cost")]
            expected += [row["migrations_per_player"], row["mean_latency_ms"]]
            np.testing.assert_allclose(calculated[0], expected, atol=1e-12, rtol=1e-12)


def test_hard_batched_costs_match_normal_episodes():
    topology = grid7()
    P = ring_uniform(topology.n_aps).P
    price = CostModel(beta_fixed=2)
    tx, migration = price.transmission(topology), price.migration(topology)
    solve = value_iteration(P, tx, migration)
    myopic = migration[:, None, :] + (P @ tx)[None, :, :]
    for sigma in (0, 0.5):
        for strategy in STRATEGIES:
            row = run_episode(RunConfig(strategy=strategy, mobility="ring_uniform", n_players=4,
                                        T=9, rho=2, sigma=sigma, seed=4, per_slot=True,
                                        cap_mode="hard", sync_mode="world_mean"))
            assert row["status"] == "ok", row["error"]
            paths = np.array([entry["aps"] for entry in row["trace"]])[:, None, :]
            rng = np.random.RandomState(row["policy_seed"])
            orders = np.array([rng.permutation(4) for _ in range(8)])[:, None, :]
            peak = np.empty((9, 1))
            calculated = play(paths, topology, tx, migration, sigma, strategy, solve, myopic,
                              orders, hard_cap=1, peak_by_slot=peak)
            expected = [row[key] / 36 for key in ("tx_cost", "mig_cost", "sync_cost", "total_cost")]
            expected += [row["migrations_per_player"], row["mean_latency_ms"]]
            np.testing.assert_allclose(calculated[0], expected, atol=1e-12, rtol=1e-12)
            assert peak.max() == row["max_players_per_edge"]
