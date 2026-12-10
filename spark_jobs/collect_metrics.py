"""Parse Spark task timing and build scaling tables from finished applications."""
import argparse
import csv
import json
import os
from pathlib import Path
from statistics import median


def events(path):
    """Yield events from a plain Spark 2 event file or Spark 3 rolling event directory."""
    if path.is_dir():
        parts = sorted((item for item in path.iterdir() if item.name.startswith("events_")),
                       key=lambda item: int(item.name.split("_")[1]))
    else:
        parts = [path]
    for part in parts:
        with part.open(encoding="utf-8") as stream:
            for line in stream:
                yield json.loads(line)


def collect(path):
    """Return successful tasks, identifying the episode stage by its named RDD."""
    stages, task_attempts = {}, []
    executors = set()
    for event in events(Path(path)):
        kind = event["Event"]
        if kind == "SparkListenerExecutorAdded":
            if event["Executor ID"] != "driver":
                executors.add(event["Executor ID"])
        elif kind in ("SparkListenerStageSubmitted", "SparkListenerStageCompleted"):
            stage = event["Stage Info"]
            rdd_names = {rdd.get("Name") for rdd in stage.get("RDD Info", [])}
            named = "edge-placement-episodes" in rdd_names
            grouped_python = (kind == "SparkListenerStageSubmitted"
                              and (event.get("Properties") or {}).get("spark.jobGroup.id")
                              == "edge-placement-sweep" and "PythonRDD" in rdd_names)
            stage_id = stage["Stage ID"]
            stages[stage_id] = stages.get(stage_id, False) or named or grouped_python
        elif kind == "SparkListenerTaskEnd" and event["Task End Reason"]["Reason"] == "Success":
            info, metrics = event["Task Info"], event["Task Metrics"]
            duration = info["Finish Time"] - info["Launch Time"]
            runtime = metrics.get("Executor Run Time", 0)
            startup = metrics.get("Executor Deserialize Time", 0)
            result = metrics.get("Result Serialization Time", 0)
            fetched = 0
            if info.get("Getting Result Time", 0):
                fetched = info["Finish Time"] - info["Getting Result Time"]
            reads = metrics.get("Shuffle Read Metrics", {})
            writes = metrics.get("Shuffle Write Metrics", {})
            task_attempts.append(dict(stage=event["Stage ID"], partition=info["Index"],
                                      executor=info["Executor ID"], duration_ms=duration,
                                      executor_ms=runtime, gc_ms=metrics.get("JVM GC Time", 0),
                                      deserialize_ms=startup,
                                      scheduler_ms=max(0, duration - runtime - startup - result - fetched),
                                      shuffle_read_bytes=reads.get("Remote Bytes Read", 0)
                                      + reads.get("Local Bytes Read", 0),
                                      shuffle_write_bytes=writes.get("Shuffle Bytes Written", 0)))
    accepted = {}
    for task in task_attempts:
        accepted.setdefault((task["stage"], task["partition"]), task)
    tasks = list(accepted.values())
    for task in tasks:
        task["episodes"] = bool(stages.get(task["stage"]))
    durations = [task["duration_ms"] for task in tasks if task["episodes"]]
    if not durations:
        raise ValueError("named episode stage not found in {}".format(path))
    typical = median(durations)
    summary = dict(task_count=len(tasks), episode_tasks=len(durations),
                   observed_executors=len(executors), task_median_ms=typical,
                   task_max_ms=max(durations), task_max_over_median=max(durations) / max(1, typical))
    for output, field in (("total_task_time_s", "duration_ms"), ("executor_run_s", "executor_ms"),
                          ("gc_s", "gc_ms"), ("deserialize_s", "deserialize_ms"),
                          ("sched_delay_s", "scheduler_ms")):
        summary[output] = sum(task[field] for task in tasks) / 1000
    summary["shuffle_bytes"] = sum(task["shuffle_read_bytes"] + task["shuffle_write_bytes"]
                                   for task in tasks)
    return tasks, summary


def write_csv(path, records):
    """Write homogeneous dictionaries to a CSV file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def run_times(path):
    """Summarize episode timings from successful Parquet rows without loading traces."""
    import pandas as pd
    rows = pd.read_parquet(path, columns=["sim_time_s", "status", "config_id"])
    if not rows.status.eq("ok").all() or rows.config_id.duplicated().any():
        raise ValueError("expected one successful Parquet row per config")
    samples = rows.sim_time_s
    summary = {"n_runs": len(samples), "run_mean_s": float(samples.mean())}
    for quantile in (0, 0.1, 0.5, 0.9, 0.95, 0.99, 1):
        summary["run_p{}_s".format(round(100 * quantile))] = float(samples.quantile(quantile))
    return summary


def scaling(root, output, records=None):
    """Combine benchmark manifests and compute speedup using matching workloads."""
    if records is None:
        records = [json.loads(path.read_text()) for path in sorted(Path(root).glob("*/metrics.json"))]
    if not records:
        raise ValueError("no benchmark metrics found")
    for row in records:
        same = [other["wall_s"] for other in records if
                other["mode"] == row["mode"] and other["E"] == 1
                and other.get("platform") == row.get("platform")]
        serial = [other["wall_s"] for other in records
                  if other["mode"] == "serial" and row["n_runs"] == other["n_runs"]
                  and other.get("platform") == row.get("platform")]
        row["speedup_vs_E1"] = (sum(same) / len(same)) / row["wall_s"] if same else None
        row["speedup_vs_serial"] = median(serial) / row["wall_s"] if serial else None
        row["efficiency"] = (row["speedup_vs_E1"] / row["E"]
                             if row["E"] and row["mode"] == "strong" and same else None)
    fields = ["mode", "E", "cores", "rep", "n_runs", "wall_s", "speedup_vs_E1",
              "speedup_vs_serial", "efficiency", "total_task_time_s", "gc_s", "sched_delay_s"]
    extra = sorted({key for row in records for key in row} - set(fields))
    write_csv(output, [{key: row.get(key) for key in fields + extra} for row in records])


def main(argv=None):
    """Read event logs, benchmark Parquet, or combine completed benchmark runs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--event")
    parser.add_argument("--parquet")
    parser.add_argument("--meta")
    parser.add_argument("--telemetry")
    parser.add_argument("--mode", default="correctness")
    parser.add_argument("--rep", type=int, default=1)
    parser.add_argument("--combine")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    if args.combine:
        scaling(args.combine, args.out)
        return
    tasks, metrics = collect(args.event)
    output = Path(args.out)
    write_csv(output.with_name("tasks.csv"), tasks)
    if args.parquet:
        metrics.update(run_times(args.parquet))
    if args.meta:
        meta = json.loads(Path(args.meta).read_text())
        metrics.update(mode=args.mode, E=meta["executors"], cores=meta["cores"], rep=args.rep,
                       wall_s=meta["wall_s"], layout=meta["layout"], start_load_1m=meta.get("start_load_1m"),
                       platform=os.environ.get("EDGE_BENCH_LABEL", "Amarel"),
                       physical_cores=int(os.environ["EDGE_PHYSICAL_CORES"]) if "EDGE_PHYSICAL_CORES" in os.environ else None)
        if "EDGE_P_CORES" in os.environ:
            metrics.update(p_cores=int(os.environ["EDGE_P_CORES"]), e_cores=int(os.environ["EDGE_E_CORES"]),
                           power_protocol="AC with caffeinate -i" if os.environ.get("EDGE_REQUIRE_AC") == "1" else None)
    if args.telemetry:
        telemetry = Path(args.telemetry)
        measurements = json.loads(telemetry.read_text())
        if measurements["child_exit"] != 0 or measurements["n_load_samples"] < 1:
            raise ValueError("benchmark telemetry does not belong to a successful attempt")
        metrics.update({key: measurements[key] for key in
                        ("start_load_1m", "mean_load_1m", "n_load_samples", "telemetry_interval_s")})
        metrics["telemetry_dir"] = telemetry.parent.name
    output.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n")
    print(json.dumps(metrics, sort_keys=True))


if __name__ == "__main__":
    main()
