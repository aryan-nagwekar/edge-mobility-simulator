"""Verify Bellman solutions, timing and multi-player placements on Python 3.5."""
import numpy as np

from edgesim.config import RunConfig
from edgesim.costs import CostModel
from edgesim.mdp import (greedy, joint_value_iteration_k2, pair_cost, policy_evaluation,
                         solve_cached, value_iteration)
from edgesim.mobility import random_walk_grid, ring_biased, ring_clockwise, ring_uniform
from edgesim.policies import MDPMMLF, Observation
from edgesim.simulate import run_episode
from edgesim.topology import grid7, grid_full


RATIOS = (0, 0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 8)


def _placement_rows(strategies, **kwargs):
    rows = [run_episode(RunConfig(strategy=name, per_slot=True, **kwargs)) for name in strategies]
    assert all(row["status"] == "ok" for row in rows), [row["error"] for row in rows]
    return rows


def test_bellman_residual_and_exact_policy_evaluation():
    topology = grid7()
    p = ring_biased(topology.n_aps).P
    costs = CostModel(beta_fixed=2, beta_dist=0.5)
    tx, migration = costs.transmission(topology), costs.migration(topology)
    result = value_iteration(p, tx, migration)
    assert result.iterations > 0
    assert np.max(np.abs(result.value - result.q.min(axis=2))) < 1e-6 * 0.1 / 1.8
    exact = policy_evaluation(p, tx, migration, result.policy)
    np.testing.assert_allclose(result.value, exact, rtol=1e-6)


def test_free_migration_clockwise_is_one_slot_ahead():
    mdp, always = _placement_rows(("MDP-single", "Always"), rho=0)
    assert mdp["n_migrations"] == always["n_migrations"] == 16
    assert [slot["edges"] for slot in mdp["trace"][:-1]] == [
        slot["edges"] for slot in always["trace"][1:]]
    assert mdp["trace"][-1]["edges"] == [int(grid7().nearest_edges[0])]


def test_free_migration_selects_expected_transmission_with_lowest_edge_tie():
    for topology, motion in [(grid7(), build(24)) for build in
                              (ring_clockwise, ring_biased, ring_uniform)] + [
                                  (grid_full(4, 1), random_walk_grid(grid_full(4, 1), 0))]:
        p = motion.P
        costs = CostModel()
        tx, migration = costs.transmission(topology), costs.migration(topology)
        result = value_iteration(p, tx, migration)
        expected = np.dot(p, tx)
        action = (np.abs(expected - expected.min(axis=1, keepdims=True)) <= 1e-12).argmax(axis=1)
        np.testing.assert_array_equal(result.policy, np.tile(action, (topology.n_edges, 1)))


def test_grid7_single_policy_dominance_for_e1_cost_ratios():
    topology = grid7()
    m, n = topology.n_edges, topology.n_aps
    always = np.tile(topology.nearest_edges, (m, 1))
    never = np.tile(np.arange(m)[:, None], (1, n))
    for mobility in (ring_clockwise(n), ring_biased(n)):
        p = mobility.P
        for gamma in (0.5, 0.9, 0.99):
            for rho in RATIOS:
                costs = CostModel(beta_fixed=rho)
                tx, mig = costs.transmission(topology), costs.migration(topology)
                optimal = solve_cached(p, tx, mig, gamma)
                best = policy_evaluation(p, tx, mig, optimal.policy, gamma)
                myopic = greedy(mig[:, None, :] + np.dot(p, tx)[None, :, :])
                # There is just one possible order for both sequential policies at K=1.
                current, ap = np.indices((m, n))
                batch = Observation(current.reshape(-1, 1), ap.reshape(-1, 1))
                ordered = MDPMMLF(optimal, topology, costs, np.zeros(1, dtype=int),
                                  prefer_stay=bool(mig.any()))
                sequence = ordered.ordered_actions(batch, np.zeros_like(batch.aps))
                np.testing.assert_array_equal(sequence.reshape(m, n), optimal.policy)
                for action in (never, always, myopic):
                    other = policy_evaluation(p, tx, mig, action, gamma)
                    assert np.max(best - other) < 1e-7


def test_expensive_migration_and_nonincreasing_clockwise_migrations():
    assert _placement_rows(("MDP-single",), rho=1e6)[0]["n_migrations"] == 0
    for gamma in (0.5, 0.9, 0.99):
        counts = [_placement_rows(("MDP-single",), rho=rho, gamma=gamma)[0]["n_migrations"]
                  for rho in RATIOS]
        assert counts == sorted(counts, reverse=True)


def test_single_player_mmlf_and_independent_heuristics():
    for rho in (0, 2):
        single, mmlf, optimal = _placement_rows(
            ("MDP-single", "MDP-MMLF", "MDP-optimal"), mobility="ring_uniform",
            T=30, rho=rho)
        assert single["trace"] == mmlf["trace"] == optimal["trace"]
        for players in (1, 2, 4, 8, 16, 32):
            single, random, mmlf = _placement_rows(
                ("MDP-single", "MDP-Random", "MDP-MMLF"), mobility="ring_uniform",
                T=15, rho=rho, n_players=players, sigma=0)
            assert single["trace"] == random["trace"] == mmlf["trace"]


def test_two_player_tensor_matches_dense_reference():
    # A small ring with eight APs and a four-edge 2x2 lattice.
    from edgesim.topology import Topology, manhattan

    aps = np.array([(0, 0), (0, 1), (0, 2), (1, 2), (2, 2), (2, 1), (2, 0), (1, 0)])
    edges = np.array([(0, 0), (0, 2), (2, 2), (2, 0)])
    topo = Topology("tiny", aps, edges, manhattan(aps, edges), manhattan(edges, edges))
    p1, p2 = ring_uniform(8).P, ring_biased(8).P
    costs = CostModel(beta_fixed=2, beta_dist=0.5, sigma=0.63, lambda_load=0.23, cap=1)
    tx, mig = costs.transmission(topo), costs.migration(topo)
    interaction = pair_cost(topo, costs)
    result = joint_value_iteration_k2(p1, p2, tx, mig, interaction, gamma=0.75)

    # Dense reference explicitly enumerates action pairs, only for this tiny topology.
    t = tx.T
    slot = (t[:, None, :, None] + t[None, :, None, :] + interaction[:, :, None, None])
    mobility = np.kron(p1, p2)
    dense = np.zeros_like(slot)
    for _ in range(150):
        expected = np.dot(mobility, (slot + 0.75 * dense).reshape(16, 64).T).T.reshape(slot.shape)
        candidates = (expected[None, None] + mig[:, None, :, None, None, None]
                      + mig[None, :, None, :, None, None])
        dense = candidates.min(axis=(2, 3))
    np.testing.assert_allclose(result.value, dense, rtol=1e-6)
    current = np.indices(dense.shape)
    first, second = np.moveaxis(result.policy, -1, 0)
    chosen = candidates[current[0], current[1], first, second, current[2], current[3]]
    np.testing.assert_allclose(chosen, dense, atol=1e-10)


def test_joint_limits_and_all_policies_see_common_paths():
    for kwargs, message in (({"n_players": 3}, "at most two"),
                            ({"n_players": 2, "joint_state_limit": 100}, "147456 states")):
        row = run_episode(RunConfig(strategy="MDP-optimal", **kwargs))
        assert row["status"] == "error" and message in row["error"]
    rows = []
    for rho in RATIOS:
        rows.extend(_placement_rows(("Never", "Always", "Myopic", "MDP-single",
                                     "MDP-Random", "MDP-MMLF", "MDP-optimal"),
                                    topology="grid_full", grid_size=2, edge_stride=1,
                                    mobility="random_walk_grid", n_players=2, rho=rho, T=8))
    paths = [[slot["aps"] for slot in row["trace"]] for row in rows]
    assert all(path == paths[0] for path in paths)
