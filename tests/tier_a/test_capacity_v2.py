"""Hard caps and world-size-normalized synchronization under the Tier A runtime."""
import numpy as np

from edgesim.config import RunConfig
from edgesim.costs import CostModel
from edgesim.simulate import run_episode
from edgesim.topology import grid7


def test_hard_cap_is_enforced_from_initial_slot():
    for strategy in ("Always", "Myopic", "MDP-single", "MDP-MMLF", "MDP-Random", "MDP-optimal"):
        players = 2 if strategy == "MDP-optimal" else 8
        row = run_episode(RunConfig(strategy=strategy, n_players=players, n0=[0] * players,
                                    T=4, cap=1, cap_mode="hard", sync_mode="world_mean", per_slot=True))
        assert row["status"] == "ok", row["error"]
        assert row["max_players_per_edge"] == 1
        assert row["overflow_rate"] == 0
        for slot in row["trace"]:
            assert len(set(slot["edges"])) == players


def test_never_records_overflow_and_impossible_assignments_fail():
    options = dict(n_players=18, n0=[0] * 18, T=4, cap=1, cap_mode="hard",
                   sync_mode="world_mean", lambda_load=2)
    never = run_episode(RunConfig(strategy="Never", **options))
    assert never["status"] == "ok", never["error"]
    assert never["max_players_per_edge"] == 18 and never["overflow_rate"] == 1
    assert never["overflow_players_per_slot"] == 17 and never["load_cost"] == 0
    for strategy in ("Always", "Myopic", "MDP-single", "MDP-MMLF", "MDP-Random"):
        row = run_episode(RunConfig(strategy=strategy, **options))
        assert row["status"] == "error" and "capacity" in row["error"]


def test_sync_normalization_uses_local_world_size():
    topology = grid7()
    placements = np.array([0, 1, 2, 5, 6, 7])
    worlds = np.array([1, 1, 1, 2, 2, 3])
    model = CostModel(sigma=2, sync_mode="world_mean")
    sync, load = model.interaction(topology, placements, worlds)
    d = topology.d_edge_edge
    assert sync == 2 * ((d[0, 1] + d[0, 2] + d[1, 2]) / 2 + d[5, 6])
    assert load == 0


def test_player_does_not_count_against_its_own_capacity():
    from types import SimpleNamespace
    from edgesim.policies import MDPMMLF, MDPRandom, MDPSingle, Observation

    topology = grid7()
    q = np.ones((16, 24, 16))
    q[0, 0, 0] = 0
    solution = SimpleNamespace(q=q, policy=q.argmin(axis=2))
    costs = CostModel(sigma=0, cap=1, cap_mode="hard")
    observation = Observation(np.array([0]), np.array([0]))
    for policy in (MDPSingle(solution, hard_cap=1),
                   MDPMMLF(solution, topology, costs, np.zeros(1)),
                   MDPRandom(solution, topology, costs, np.zeros(1), np.random.RandomState(0))):
        np.testing.assert_array_equal(policy.act(observation), [0])


def test_hard_order_counts_each_decided_or_undecided_player_once():
    from types import SimpleNamespace
    from edgesim.policies import MDPMMLF, MDPRandom, Observation

    topology = grid7()
    q = np.full((16, 24, 16), 9.0)
    q[0, 0, [0, 1, 2]] = [4, 0, 1]
    q[1, 0, [0, 1, 2]] = [1, 5, 0]
    solution = SimpleNamespace(q=q)
    costs = CostModel(sigma=0, cap=1, cap_mode="hard")
    obs = Observation(np.array([[0, 1]]), np.array([[0, 0]]))
    for policy in (MDPMMLF(solution, topology, costs, np.zeros(2)),
                   MDPRandom(solution, topology, costs, np.zeros(2), np.random.RandomState(0))):
        # Player 0 cannot take player 1's current edge, so moves to 2.
        # Player 1 cannot take edge 2, so uses edge 0 vacated by player 0.
        np.testing.assert_array_equal(policy.ordered_actions(obs, np.array([[0, 1]])), [[2, 0]])
        # Reversing priority reverses which player gets edge 2.
        np.testing.assert_array_equal(policy.ordered_actions(obs, np.array([[1, 0]])), [[1, 2]])
