"""Acceptance tests for the Python 3.5-compatible simulator."""
import numpy as np

from edgesim.config import RunConfig
from edgesim.mobility import ring_biased, ring_clockwise, ring_uniform
from edgesim.simulate import run_episode
from edgesim.topology import grid7


def test_grid7_clockwise_and_unique_nearest():
    topology = grid7()
    assert topology.n_aps == 24 and topology.n_edges == 16
    np.testing.assert_array_equal(topology.aps, [
        (0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (0, 6),
        (1, 6), (2, 6), (3, 6), (4, 6), (5, 6), (6, 6),
        (6, 5), (6, 4), (6, 3), (6, 2), (6, 1), (6, 0),
        (5, 0), (4, 0), (3, 0), (2, 0), (1, 0)])
    np.testing.assert_array_equal(topology.edges, [
        (1, 1), (1, 2), (1, 3), (1, 4), (1, 5),
        (2, 5), (3, 5), (4, 5), (5, 5), (5, 4), (5, 3),
        (5, 2), (5, 1), (4, 1), (3, 1), (2, 1)])
    assert topology.central == (3, 3)
    assert np.all((topology.d_ap_edge == topology.d_ap_edge.min(axis=1)[:, None]).sum(axis=1) == 1)


def test_always_migrates_16_times_in_one_lap():
    result = run_episode(RunConfig(strategy="Always", rho=2, per_slot=True))
    assert result["status"] == "ok", result["error"]
    trace = result["trace"]
    assert trace[0]["aps"] == trace[-1]["aps"] == [0]
    assert result["n_migrations"] == 16
    assert result["mig_cost"] == 32
    assert trace[0]["migrated"] == [False] and trace[0]["mig_cost"] == 0
    topology = grid7()
    for current, following in zip(trace, trace[1:]):
        assert following["edges"] == [int(topology.nearest_edges[current["aps"][0]])]


def test_baselines_and_cost_components():
    never = run_episode(RunConfig(strategy="Never", rho=2, per_slot=True))
    assert never["status"] == "ok", never["error"]
    assert never["n_migrations"] == never["mig_cost"] == 0
    myopic = run_episode(RunConfig(strategy="Myopic", n0=[1], T=2, per_slot=True))
    assert myopic["status"] == "ok", myopic["error"]
    assert myopic["trace"][1]["edges"] == [1]
    assert myopic["trace"][1]["latency_ms"] == [7.0]

    shared = run_episode(RunConfig(strategy="Never", n_players=2, n0=[0, 12], T=1))
    split = run_episode(RunConfig(strategy="Never", n_players=2, n0=[0, 12], T=1, worlds=[0, 1]))
    loaded = run_episode(RunConfig(strategy="Never", n_players=2, n0=[0, 0], T=1, lambda_load=3))
    assert shared["sync_cost"] == 4 and split["sync_cost"] == 0
    assert loaded["load_cost"] == 3 and loaded["total_cost"] == loaded["tx_cost"] + 3


def test_serial_determinism():
    cfg = RunConfig(mobility="ring_biased", strategy="Myopic", n_players=3, rho=2,
                    seed=42, T=40, per_slot=True)
    first = run_episode(cfg)
    second = run_episode(dict(reversed(sorted(cfg.to_dict().items()))))
    assert first["status"] == second["status"] == "ok"
    first.pop("sim_time_s")
    second.pop("sim_time_s")
    assert first == second


def test_invalid_config_returns_error_row():
    result = run_episode({"T": 0})
    assert result["status"] == "error"
    assert "positive integer" in result["error"]
    assert result["total_cost"] is None


def test_ring_probabilities_and_sampling():
    np.testing.assert_allclose(ring_biased(24).P[0, [0, 1, 23]], [0.3, 0.6, 0.1])
    np.testing.assert_allclose(ring_uniform(24).P[0, [0, 1, 23]], [1.0 / 3] * 3)
    for build, probabilities in ((ring_biased, [0.3, 0.6, 0.1]),
                                  (ring_uniform, [1.0 / 3] * 3)):
        matrix = build(24).P
        np.testing.assert_allclose(matrix.sum(axis=1), 1)
        for ap in range(24):
            np.testing.assert_allclose(matrix[ap, [ap, (ap + 1) % 24, (ap - 1) % 24]],
                                       probabilities)
    path = ring_clockwise(24).sample_path(23, 3, np.random.RandomState(0))
    np.testing.assert_array_equal(path, [23, 0, 1])


def test_generalized_topologies():
    from edgesim.topology import grid_full, grid_ring

    for side in (7, 9, 11):
        ring = grid_ring(side)
        assert ring.n_aps == 4 * side - 4
        assert ring.n_edges == 4 * side - 12
    for side, stride in ((7, 2), (8, 3), (11, 4)):
        full = grid_full(side, stride)
        assert full.n_aps == side ** 2
        assert full.n_edges == len(range(0, side, stride)) ** 2


def test_common_random_paths():
    rows = [run_episode(RunConfig(mobility="ring_biased", n_players=2, T=40, seed=4,
                                  strategy=strategy, rho=rho, per_slot=True))
            for strategy in ("Always", "Never", "Myopic") for rho in (0, 2, 8)]
    assert all(row["status"] == "ok" for row in rows)
    assert len(set(row["path_seed"] for row in rows)) == 1
    assert len(set(row["policy_seed"] for row in rows)) == len(rows)
    paths = [[slot["aps"] for slot in row["trace"]] for row in rows]
    assert all(path == paths[0] for path in paths)
