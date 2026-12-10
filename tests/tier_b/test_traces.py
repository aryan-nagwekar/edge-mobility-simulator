"""Verify offline preprocessing, dataset splits and simulator playback."""
import json

import numpy as np

from edgesim.config import RunConfig
from edgesim.simulate import run_episode
from edgesim.topology import load_npz
from traces.build_topology import connected_cells, estimate_transition, main, resample
from traces.parse_sf import parse_sf
from traces.parse_tdrive import parse_tdrive


def _read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_cabspotting_reversed_and_tdrive_lon_first(tmp_path):
    sf = tmp_path / "new_cab.txt"
    sf.write_text("37.76 -122.42 0 240\n37.75 -122.41 1 120\n")
    assert parse_sf(sf) == [(120, 37.75, -122.41), (240, 37.76, -122.42)]
    tdrive = tmp_path / "1.txt"
    tdrive.write_text("1,2008-02-02 08:02:00,116.4,39.9\n1,2008-02-02 08:00:00,116.3,39.8\n")
    first, second = parse_tdrive(tdrive)
    assert first == (1201910400, 39.8, 116.3)
    assert second == (first[0] + 120, 39.9, 116.4)


def test_resampling_splits_gaps_and_invalid_cells():
    fixes = [(0, (0, 0)), (100, (0, 1)), (240, (0, 0)), (960, (0, 1)),
             (1080, (5, 5)), (1200, (0, 0))]
    sessions = list(resample("cab", fixes, {(0, 0): 0, (0, 1): 1}, 120, 600, 1))
    assert [record["aps"] for record in sessions] == [[1, 1, 0], [1], [0]]
    assert [record["carry_forward_slots"] for record in sessions] == [1, 0, 0]
    assert [record["start_unix_s"] for record in sessions] == [0, 960, 1200]


def test_components_and_fit_use_observed_training_transitions():
    cells = connected_cells({(0, 0): 4, (0, 1): 3, (0, 2): 4, (5, 5): 9, (0, 3): 1}, 2)
    assert cells == [(0, 0), (0, 1), (0, 2)]
    transition = estimate_transition(cells, [{"aps": [0, 2, 1, 2]}])
    np.testing.assert_allclose(transition.sum(axis=1), 1)
    assert transition[0, 2] > 0.99
    assert transition[2, 0] == 0


def test_sf_pipeline_writes_disjoint_splits_and_playable_topology(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    out = tmp_path / "processed"
    for cab in range(4):
        fixes = [(37.761, -122.439 + 0.0055 * (i % 10), 0, i * 120) for i in range(40) if i != 10]
        lines = ["{} {} {} {}\n".format(*fix) for fix in reversed(fixes)]
        (raw / f"new_{cab}.txt").write_text("".join(lines))
    main(["--source", "sf", "--raw-dir", str(raw), "--out", str(out),
          "--edges", "8", "--min-points", "1"])
    summary = json.loads((out / "summary.json").read_text())
    assert summary["n_sessions"] == 4
    assert summary["train_carry_forward_fraction"] == summary["test_carry_forward_fraction"] == 1 / 40
    train = _read_jsonl(out / "sessions_train.jsonl")
    test = _read_jsonl(out / "sessions_test.jsonl")
    assert {s["cab"] for s in train}.isdisjoint({s["cab"] for s in test})
    topology = load_npz(str(out / "topology.npz"))
    hops = load_npz(str(out / "topology.npz"), metric="hops")
    assert topology.unit == "km" and hops.unit == "hops"
    assert topology.n_edges == 8
    np.testing.assert_array_equal(topology.ap_edge_hops, hops.d_ap_edge)
    np.testing.assert_allclose(np.load(out / "P_train.npy"), estimate_transition(topology.aps, train))
    for split in ("train", "test"):
        result = run_episode(RunConfig(topology="sf_map", topology_path=str(out / "topology.npz"),
                                       mobility="trace", trace_split=split, strategy="Myopic", T=30))
        assert result["status"] == "ok", result["error"]
