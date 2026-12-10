"""Batch independent E5 episodes while retaining the simulator's slot timing."""
import numpy as np

from edgesim.config import RunConfig
from edgesim.costs import CostModel
from edgesim.mdp import value_iteration
from edgesim.policies import MDPMMLF, Observation, assign_feasible
from edgesim.rng import seed_for

STRATEGIES = ("Never", "Always", "Myopic", "MDP-single", "MDP-MMLF", "MDP-Random")
METRICS = ("tx", "mig", "sync", "total", "migrations", "latency")


def myopic_table(P, tx, migration):
    """Evaluate existing Myopic choices for every current edge and AP."""
    q = migration[:, None, :] + (P @ tx)[None, :, :]
    winner = q.argmin(axis=2)
    optimum = np.take_along_axis(q, winner[:, :, None], axis=2)[:, :, 0]
    current = np.arange(len(migration))
    staying = q[current, :, current]
    return np.where(np.abs(staying - optimum) <= 1e-12, current[:, None], winner)


def random_orders(rho, sigma, m, k, horizon, split, groups, hard_cap=None):
    """Generate each group's independent policy RNG stream and slot permutations."""
    result = []
    for seed_index in range(groups):
        config = RunConfig(experiment="e5_revised_v2" if hard_cap else "e5_revised", topology="sf_map",
                           topology_path=f"data/processed/sf_map_m{m}/topology.npz",
                           mobility="trace", trace_split=split, strategy="MDP-Random",
                           n_players=k, rho=rho, sigma=sigma, T=horizon, seed=seed_index,
                           cap=hard_cap or 1, cap_mode="hard" if hard_cap else "soft",
                           sync_mode="world_mean" if hard_cap else "pair_sum")
        rng = np.random.RandomState(seed_for(config.config_id, seed_index))
        result.append([rng.permutation(k) for _ in range(horizon - 1)])
    return np.asarray(result).transpose(1, 0, 2)


def play(paths, topology, tx, migration, sigma, strategy, solution, myopic,
         orders=None, discount=None, peak_by_slot=None, hard_cap=None, placements_by_slot=None, forced_by_slot=None):
    """Return per-player per-slot costs, migrations per player per episode and latency in ms.

    Paths are shaped (slots, episodes, players). The game world is shared by all
    players, and load cost is disabled, as in the E5 experiment.
    """
    horizon, episodes, k = paths.shape
    initial = topology.nearest_edges[paths[0]]
    if hard_cap is not None and strategy != "Never":
        initial = assign_feasible(tx[paths[0]], hard_cap)
    placements = previous = initial
    left, right = np.triu_indices(k, k=1)
    distance = topology.d_edge_edge
    costs = np.zeros((episodes, len(METRICS)))
    coordinated = (strategy in ("MDP-MMLF", "MDP-Random") and k > 1
                   and (sigma != 0 or hard_cap is not None))
    pair_sigma = sigma / max(1, k-1) if hard_cap is not None else sigma
    if coordinated:
        costs_model = CostModel(sigma=sigma, cap=hard_cap or 1,
                                cap_mode="hard" if hard_cap else "soft",
                                sync_mode="world_mean" if hard_cap else "pair_sum")
        heuristic = MDPMMLF(solution, topology, costs_model,
                            np.zeros(k, dtype=int), prefer_stay=bool(migration.any()))
    weights = np.ones(horizon) if discount is None else discount ** np.arange(horizon)
    for t, aps in enumerate(paths):
        weight = weights[t]
        if placements_by_slot is not None:
            placements_by_slot[t] = placements
        forced = None if forced_by_slot is None or t + 1 == horizon else forced_by_slot[t + 1]
        if peak_by_slot is not None:
            peak_by_slot[t] = (placements[:, :, None] == placements[:, None, :]).sum(axis=2).max(axis=1)
        costs[:, 0] += weight * tx[aps, placements].sum(axis=1)
        costs[:, 1] += weight * migration[previous, placements].sum(axis=1)
        if sigma and k > 1:
            costs[:, 2] += weight * pair_sigma * distance[placements[:, left], placements[:, right]].sum(axis=1)
        costs[:, 4] += (previous != placements).sum(axis=1)
        costs[:, 5] += weight * (5 + 2 * topology.ap_edge_hops[aps, placements]).sum(axis=1)
        if t + 1 == horizon:
            break
        previous = placements
        if strategy == "Always":
            placements = (topology.nearest_edges[aps] if hard_cap is None else
                          assign_feasible(tx[aps], hard_cap, previous=previous, forced=forced))
        elif strategy == "Myopic":
            placements = (myopic[previous, aps] if hard_cap is None else assign_feasible(
                myopic[previous, aps], hard_cap, previous, previous, forced))
        elif coordinated:
            observation = Observation(previous, aps)
            order = heuristic.player_order(observation) if strategy == "MDP-MMLF" else orders[t]
            placements = heuristic.ordered_actions(observation, order, forced)
        elif strategy != "Never":
            if hard_cap is None:
                placements = solution.policy[previous, aps]
            else:
                current = previous if migration.any() else None
                placements = assign_feasible(solution.q[previous, aps], hard_cap, current, previous, forced)
    costs /= k
    costs[:, [0, 1, 2, 5]] /= weights.sum()
    costs[:, 3] = costs[:, :3].sum(axis=1)
    return costs


def evaluate(paths, topology, P, rho, sigma, split, strategies=STRATEGIES, solved=None,
             hard_cap=None):
    """Return episode metric arrays by strategy on the same observed AP trajectories."""
    horizon, groups, k = paths.shape
    if solved is None:
        costs = CostModel(beta_fixed=rho)
        tx, migration = costs.transmission(topology), costs.migration(topology)
        solved = (tx, migration, value_iteration(P, tx, migration), myopic_table(P, tx, migration))
    tx, migration, solution, myopic = solved
    if hard_cap is not None:
        myopic = migration[:, None, :] + (P @ tx)[None, :, :]
    results = {}
    for strategy in strategies:
        if strategy in ("MDP-MMLF", "MDP-Random") and (k == 1 or (sigma == 0 and hard_cap is None)):
            if "MDP-single" in results:
                results[strategy] = results["MDP-single"]
                continue
        orders = None
        if strategy == "MDP-Random" and k > 1 and (sigma or hard_cap is not None):
            orders = random_orders(rho, sigma, topology.n_edges, k, horizon, split, groups, hard_cap)
        results[strategy] = play(paths, topology, tx, migration, sigma, strategy,
                                 solution, myopic, orders, hard_cap=hard_cap)
    return results
