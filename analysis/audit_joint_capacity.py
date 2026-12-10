"""Solve the cap-one joint control problem and evaluate the competing policies."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from analysis.validate_optimal import evaluate_joint
from edgesim.costs import CostModel
from edgesim.mdp import joint_value_iteration_k2, pair_cost, value_iteration
from edgesim.mobility import ring_uniform
from edgesim.policies import MDPMMLF, Observation, assign_feasible
from edgesim.topology import grid7


def main():
    """Write discounted exact and simulated scores for the nine grid7 settings."""
    topology = grid7()
    n, m = topology.n_aps, topology.n_edges
    P = ring_uniform(n).P
    gamma = 0.9
    episodes, slots = 4096, 150
    rng = np.random.RandomState(541)
    paths = np.empty((slots, episodes, 2), dtype=int)
    paths[0] = rng.randint(n, size=(episodes, 2))
    paths[1:] = (paths[0] + rng.randint(-1, 2, size=paths[1:].shape).cumsum(axis=0)) % n
    random_order = rng.randint(2, size=(slots-1, episodes)).astype(bool)
    shape = (m, m, n, n)
    m1, m2, n1, n2 = np.indices(shape).reshape(4, -1)
    observation = Observation(np.column_stack((m1, m2)), np.column_stack((n1, n2)))
    orders = [np.broadcast_to(order, observation.aps.shape) for order in ((0, 1), (1, 0))]
    records = []
    for rho in (0.5, 2, 4):
        for sigma in (0, 0.5, 2):
            costs = CostModel(beta_fixed=rho, sigma=sigma, cap=1, cap_mode="hard", sync_mode="world_mean")
            tx, migration, interaction = costs.transmission(topology), costs.migration(topology), pair_cost(topology, costs)
            single = value_iteration(P, tx, migration, gamma)
            optimum = joint_value_iteration_k2(P, P, tx, migration, interaction, gamma, hard_cap=1)
            current = observation.placements
            heuristic = MDPMMLF(single, topology, costs, np.zeros(2, dtype=int))
            tables = {
                "MDP-optimal": [optimum.policy],
                "MDP-MMLF": [heuristic.ordered_actions(observation, heuristic.player_order(observation)).reshape(shape+(2,))],
                "MDP-Random": [heuristic.ordered_actions(observation, order).reshape(shape+(2,)) for order in orders],
                "MDP-single": [assign_feasible(single.q[current, observation.aps], 1, current,
                                                current).reshape(shape+(2,))],
            }
            aps = np.indices((n,n)).reshape(2,-1).T
            initial = assign_feasible(tx[aps], 1)
            c0 = tx[aps, initial].sum(axis=1) + interaction[initial[:,0], initial[:,1]]
            reference, reference_bound = evaluate_joint(P,P,tx,migration,interaction,tables["MDP-optimal"],gamma)
            np.testing.assert_allclose(reference, optimum.value, atol=1e-6, rtol=0)
            reference_sim = None
            for strategy, actions in tables.items():
                assert all(np.all(table[...,0] != table[...,1]) for table in actions)
                values, bound = evaluate_joint(P,P,tx,migration,interaction,actions,gamma)
                minimum = float((values-reference).min())
                if minimum < -(bound+reference_bound+1e-9):
                    raise AssertionError((rho,sigma,strategy,minimum))
                expected = (c0 + gamma*values[initial[:,0],initial[:,1],aps[:,0],aps[:,1]]).mean()/2
                edge = previous = assign_feasible(tx[paths[0]], 1)
                discounted = np.zeros(episodes)
                total = np.zeros(episodes)
                for slot, ap in enumerate(paths):
                    cost = tx[ap,edge].sum(axis=1)+migration[previous,edge].sum(axis=1)+interaction[edge[:,0],edge[:,1]]
                    total += cost/2
                    discounted += (gamma**slot)*cost/2
                    if slot+1<slots:
                        state = (edge[:,0],edge[:,1],ap[:,0],ap[:,1])
                        next_edge = actions[0][state]
                        if len(actions)==2:
                            next_edge = np.where(random_order[slot,:,None],actions[1][state],next_edge)
                        previous,edge = edge,next_edge
                if reference_sim is None:
                    reference_sim = discounted
                gap = discounted-reference_sim
                padding = t.ppf(.975,episodes-1)*gap.std(ddof=1)/np.sqrt(episodes)
                records.append(dict(rho=rho,sigma=sigma,cap=1,strategy=strategy,n_episodes=episodes,
                                    solver_seconds=optimum.wall_s, exact_discounted_cost_per_player=expected,
                                    simulated_discounted_cost_per_player=discounted.mean(),
                                    simulated_cost_per_player_slot=total.mean()/slots,
                                    min_state_gap_to_optimal=minimum, residual_bound=bound,
                                    paired_discounted_gap=gap.mean(),
                                    paired_gap_ci_low=gap.mean()-padding,paired_gap_ci_high=gap.mean()+padding))
            print(f"rho={rho:g}, sigma={sigma:g}: optimal dominance verified",flush=True)
    out=Path("results/capacity_audit")
    out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(records).to_csv(out/"grid7_joint.csv",index=False)


if __name__ == "__main__":
    main()
