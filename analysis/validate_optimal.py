"""Evaluate grid7 two-player policies by solving their discounted cost systems."""
import csv
from itertools import product
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, eye
from scipy.sparse.linalg import bicgstab, gmres

from edgesim.costs import CostModel
from edgesim.mdp import greedy, pair_cost, solve_cached
from edgesim.mobility import ring_uniform
from edgesim.policies import MDPMMLF, Observation
from edgesim.topology import grid7


def evaluate_joint(p1, p2, tx, migration, interaction, action_tables, gamma):
    """Solve (I - gamma P_pi) v = c_pi for joint states in (M,M,N,N) order.

    Action tables have shape (M,M,N,N,2) and equal weights. A single table
    represents a deterministic policy. Multiple tables encode random orders.
    Returns V and a bound on the maximum absolute numerical error in cost units.
    """
    n, m = tx.shape
    shape = (m, m, n, n)
    old1, old2, ap1, ap2 = np.indices(shape).reshape(4, -1)
    rows = np.arange(old1.size)
    supports = []
    for transition in (p1, p2):
        neighbors = np.zeros((n, int(np.count_nonzero(transition, axis=1).max())), dtype=int)
        probabilities = np.zeros_like(neighbors, dtype=float)
        for ap, row in enumerate(transition):
            nonzero = row.nonzero()[0]
            neighbors[ap, :len(nonzero)] = nonzero
            probabilities[ap, :len(nonzero)] = row[nonzero]
        supports.append((neighbors, probabilities))
    (neighbors1, probs1), (neighbors2, probs2) = supports
    r, c, p = [], [], []
    immediate = np.zeros(rows.size)
    tx1, tx2 = p1 @ tx, p2 @ tx
    weight = 1 / len(action_tables)
    for table in action_tables:
        next1, next2 = table.reshape(-1, 2).T
        immediate += weight * (
            migration[old1, next1] + migration[old2, next2] + interaction[next1, next2]
            + tx1[ap1, next1] + tx2[ap2, next2])
        for a, b in product(range(probs1.shape[1]), range(probs2.shape[1])):
            probability = weight * probs1[ap1, a] * probs2[ap2, b]
            active = probability > 0
            destinations = np.ravel_multi_index(
                (next1, next2, neighbors1[ap1, a], neighbors2[ap2, b]), shape)
            r.append(rows[active])
            c.append(destinations[active])
            p.append(probability[active])
    transition = csr_matrix((np.concatenate(p), (np.concatenate(r), np.concatenate(c))),
                            shape=(rows.size, rows.size))
    np.testing.assert_allclose(np.asarray(transition.sum(axis=1)).ravel(), 1)
    system = eye(rows.size, format="csr") - gamma * transition
    value, status = bicgstab(system, immediate, rtol=1e-12, atol=0, maxiter=500)
    if status:
        value, status = gmres(system, immediate, rtol=1e-12, atol=0, maxiter=100)
    residual_bound = np.max(np.abs(system @ value - immediate)) / (1 - gamma)
    if status or residual_bound > 5e-8:
        raise RuntimeError(f"joint policy evaluation failed: status {status}, bound {residual_bound}")
    return value.reshape(shape), float(residual_bound)


def validate_grid7():
    """Compare all seven Fig. 8 policies pointwise by stationary discounted value."""
    topology = grid7()
    m, n = topology.n_edges, topology.n_aps
    p = ring_uniform(n).P
    gamma = 0.9
    costs = CostModel(beta_fixed=2)
    tx, migration = costs.transmission(topology), costs.migration(topology)
    interaction = pair_cost(topology, costs)
    independent = solve_cached(p, tx, migration, gamma)
    optimum = solve_cached(p, tx, migration, gamma, interaction)
    shape = (m, m, n, n)
    m1, m2, n1, n2 = np.indices(shape)
    observations = Observation(np.column_stack((m1.ravel(), m2.ravel())),
                               np.column_stack((n1.ravel(), n2.ravel())))
    heuristic = MDPMMLF(independent, topology, costs, np.zeros(2, dtype=int))
    worlds = (0, 1)
    fixed_orders = [np.broadcast_to(order, observations.aps.shape) for order in (worlds, worlds[::-1])]
    myopic = greedy(migration[:, None, :] + (p @ tx)[None, :, :])
    tables = {
        "MDP-optimal": [optimum.policy],
        "Never": [np.stack((m1, m2), axis=-1)],
        "Always": [topology.nearest_edges[observations.aps].reshape(shape + (2,))],
        "Myopic": [np.stack((myopic[m1, n1], myopic[m2, n2]), axis=-1)],
        "MDP-single": [np.stack((independent.policy[m1, n1], independent.policy[m2, n2]), axis=-1)],
        "MDP-Random": [heuristic.ordered_actions(observations, order).reshape(shape + (2,))
                       for order in fixed_orders],
        "MDP-MMLF": [heuristic.ordered_actions(
            observations, heuristic.player_order(observations)).reshape(shape + (2,))],
    }
    reference, _ = evaluate_joint(p, p, tx, migration, interaction, tables["MDP-optimal"], gamma)
    np.testing.assert_allclose(reference, optimum.value, atol=1e-6, rtol=0)
    report = []
    for strategy, variants in tables.items():
        value, bound = evaluate_joint(p, p, tx, migration, interaction, variants, gamma)
        advantage = value - reference
        if advantage.min() < -2e-7:
            raise AssertionError(f"{strategy} beat joint optimal by {-advantage.min()} in some state")
        report.append(dict(strategy=strategy, states=value.size, mean_value=value.mean(),
                           min_gap_to_optimal=advantage.min(), max_gap_to_optimal=advantage.max(),
                           residual_error_bound=bound))
    return optimum, report


def main():
    """Write the grid7 stationary-policy comparison and print joint solve timing."""
    solution, rows = validate_grid7()
    output = Path("results/joint_policy_validation.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"grid7 joint MDP: {solution.value.size} states, {solution.iterations} iterations, "
          f"{solution.wall_s:.6f} s")
    print(f"Pointwise dominance verified for {len(rows)} policies; "
          f"maximum evaluation error bound {max(row['residual_error_bound'] for row in rows):.3g}")
    print(output)


if __name__ == "__main__":
    main()
