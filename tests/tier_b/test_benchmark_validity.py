"""Verify native benchmark cohort checks and the selected speedup table."""
import json

from analysis.benchmark_validity import assess, flagged, publish


def _trials(mode, e, times, load):
    return [dict(mode=mode, E=e, rep=rep, n_runs=40, platform="test",
                 wall_s=wall, mean_load_1m=load, telemetry_interval_s=30, n_load_samples=1)
            for rep, wall in enumerate(times, 1)]


def _save(root, trials):
    for record in trials:
        work = root / f"{record['mode']}-{record['E']}-{record['rep']}"
        work.mkdir(parents=True)
        (work / "metrics.json").write_text(json.dumps(record))


def test_high_load_is_flagged_without_itself_triggering_reruns():
    stats = assess(_trials("strong", 1, [10, 20, 30], 2.5))
    assert stats["wall_cv"] == 0.5
    assert stats["reasons"] == ["wall-time CV > 10%"]
    high = assess(_trials("strong", 1, [20, 20, 20], 4.01))
    assert high["reasons"] == [] and high["load_flags"] == [1, 2, 3]
    assert assess(_trials("strong", 1, [20, 20, 20], 4))["load_flags"] == []
    assert assess(_trials("weak", 2, [20, 20, 20], 3))["reasons"] == []


def test_publish_prefers_rerun_and_keeps_remaining_reference_flag(tmp_path):
    (tmp_path / "machine.json").write_text(json.dumps(
        dict(executors=[1, 2], platform="test", e_cores=0)))
    for mode in ("strong", "weak"):
        _save(tmp_path, _trials(mode, 1, [20, 40, 60] if mode == "strong" else [40, 40, 40], 3 if mode == "strong" else 1))
        _save(tmp_path, _trials(mode, 2, [20, 20, 20], 1))
    _save(tmp_path / "validation_reruns", _trials("strong", 1, [20, 30, 40], 4.1))
    _save(tmp_path, _trials("serial", 0, [60], 1))
    assert set(flagged(tmp_path)) == {("strong", 1)}
    rows = {(row["mode"], row["E"]): row for row in publish(tmp_path)}
    assert rows["strong", 1]["selected_pass"] == "rerun"
    assert rows["strong", 2]["speedup"] == 1.5
    assert rows["strong", 2]["reference_has_flags"]
    assert rows["weak", 2]["speedup"] == 4
    assert rows["strong", 2]["speedup_vs_serial"] == 3
    assert rows["strong", 1]["selected_high_load_reps"] == "1,2,3"
    assert rows["strong", 1]["mean_load_rep_1"] == 4.1
    assert (tmp_path / "per_run_load.csv").is_file()
    assert (tmp_path / "speedup_table.md").is_file()
