"""Check Phase 3 solver ablation, workload placement and concurrent trace playback."""
import numpy as np

from edgesim.config import RunConfig
from edgesim.costs import CostModel
from edgesim.mdp import value_iteration, value_iteration_naive
from edgesim.mobility import TraceMobility, ring_biased
from edgesim.topology import grid7
from spark_jobs.sweep import cache_key, partition_configs


def test_naive_ablation_matches_vectorized():
    topology = grid7()
    cost = CostModel(beta_fixed=2)
    transition = ring_biased(topology.n_aps).P
    tx, migration = cost.transmission(topology), cost.migration(topology)
    fast = value_iteration(transition, tx, migration, gamma=0.5)
    slow = value_iteration_naive(transition, tx, migration, gamma=0.5)
    assert fast.iterations == slow.iterations
    np.testing.assert_array_equal(fast.policy, slow.policy)
    np.testing.assert_allclose(fast.value, slow.value)


def test_partition_layouts_preserve_every_run():
    configs = [RunConfig(strategy=strategy, seed=seed, n_players=2).to_dict()
               for strategy in ("Always", "MDP-MMLF", "MDP-optimal") for seed in range(10)]
    assert cache_key(configs[10]) == cache_key(configs[11])
    for layout in ("grouped", "interleaved", "hash"):
        buckets = partition_configs(configs, 4, layout)
        assert len(buckets) == 4
        assert sorted(RunConfig.from_dict(c).config_id for b in buckets for c in b) == sorted(
            RunConfig.from_dict(c).config_id for c in configs)


def test_concurrent_trace_paths_align_distinct_cabs():
    sessions = [
        {"cab": "A", "start_unix_s": 0, "aps": [0, 1, 2, 3]},
        {"cab": "B", "start_unix_s": 120, "aps": [1, 2, 3]},
        {"cab": "C", "start_unix_s": 600, "aps": [0, 1, 2]},
        {"cab": "A", "start_unix_s": 600, "aps": [0, 1]},
    ]
    motion = TraceMobility(sessions, np.eye(4), slot_s=120)
    paths = motion.concurrent_paths(2, 3, np.random.RandomState(1))
    np.testing.assert_array_equal(paths, [[1, 1], [2, 2], [3, 3]])


def test_seeded_single_trace_samples_the_original_window_order():
    sessions = [{"aps": [1, 2, 0, 2]}, {"aps": [1]}, {"aps": [2, 1, 0]}]
    motion = TraceMobility(sessions, np.eye(3))
    expected = [[1, 2], [2, 0], [0, 2], [2, 1], [1, 0]]
    for seed in range(30):
        draw = np.random.RandomState(seed).randint(len(expected))
        sample = motion.seeded_paths(1, 2, seed)
        np.testing.assert_array_equal(sample[:, 0], expected[draw])
        assert not sample.flags.writeable


def test_peak_occupancy_counts_players_sharing_one_edge():
    from edgesim.simulate import run_episode

    row = run_episode(RunConfig(strategy="Never", n_players=4, n0=[0, 0, 0, 0], T=1))
    assert row["status"] == "ok", row["error"]
    assert row["max_players_per_edge"] == 4
