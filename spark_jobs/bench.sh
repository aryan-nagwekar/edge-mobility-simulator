#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
mode="${1:?provide pilot, strong, weak, overhead or serial}"
executors="${2:?provide executor count}"
rep="${3:?provide repetition number}"
base="${EDGE_BENCH_DIR:?set EDGE_BENCH_DIR to a shared absolute path}"
analysis_python="${EDGE_ANALYSIS_PYTHON:-python3}"
timeout_s="${EDGE_TIMEOUT_S:-3300}"
layout="${EDGE_LAYOUT:-interleaved}"
case "$executors" in 1|2|4|8) ;; *) echo "Executors must be 1, 2, 4, or 8" >&2; exit 2;; esac
case "$rep" in 1|2|3) ;; *) echo "Repetition must be 1, 2, or 3" >&2; exit 2;; esac
if [[ "$mode" == pilot ]]; then
    runs="${EDGE_PILOT_RUNS:?set EDGE_PILOT_RUNS}"
    tag="$mode-$runs-r$rep"
else
    tag="$mode-e$executors-r$rep"
fi
work="$base/$tag"
mkdir -p "$work/events" "$work/runs_meta"
case "$mode" in
    pilot)
        [[ "$executors" == 1 ]]
        template="$root/experiments/B1.json"
        ;;
    weak)
        template="$root/experiments/B2.json"
        runs="$((400 * executors))"
        ;;
    overhead)
        [[ "$executors" == 8 ]]
        template="$root/experiments/B3.json"
        runs=50
        ;;
    strong|serial)
        experiment="${EDGE_B1_SPEC:?set EDGE_B1_SPEC to the calibrated B1 JSON}"
        ;;
    *) echo "Unknown benchmark mode: $mode" >&2; exit 2 ;;
esac
if [[ "$mode" != strong && "$mode" != serial ]]; then
    experiment="$work/experiment.json"
    "$analysis_python" -m spark_jobs.benchmark_spec --template "$template" --out "$experiment" --runs "$runs"
fi
if [[ -e "$work/metrics.json" ]]; then
    echo "Measurements already exist in $work" >&2
    exit 2
fi
if [[ "$mode" == serial ]]; then
    "$analysis_python" - "$work" "$experiment" "$rep" <<'PY'
import json
import os
from pathlib import Path
import sys
import time

from edgesim.config import expand_experiment
from edgesim.simulate import run_episode

work, source, rep = sys.argv[1:]
work = Path(work)
load = os.getloadavg()[0]
start = time.perf_counter()
configs = list(expand_experiment(json.loads(Path(source).read_text())))
with (work / "results.jsonl").open("w") as stream:
    for config in configs:
        row = run_episode(config)
        if row["status"] != "ok":
            raise ValueError(row["error"])
        stream.write(json.dumps(row) + "\n")
metrics = dict(mode="serial", E=0, cores=1, rep=int(rep), n_runs=len(configs),
               wall_s=time.perf_counter() - start, start_load_1m=load, platform=os.environ.get("EDGE_BENCH_LABEL", "Amarel"),
               physical_cores=int(os.environ["EDGE_PHYSICAL_CORES"]) if "EDGE_PHYSICAL_CORES" in os.environ else None)
(work / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
print(json.dumps(metrics, sort_keys=True))
PY
    exit
fi
archive="$root/dist/edgesim.zip"
if [[ ! -f "$archive" ]]; then make zip; fi
master="${EDGE_SPARK_MASTER:?set EDGE_SPARK_MASTER}"
if [[ "${EDGE_MEASURE_LOAD:-0}" == 1 ]]; then
    timed=("$analysis_python" -m spark_jobs.timeout_exec)
elif command -v timeout >"/dev/null"; then
    timed=(timeout)
else
    timed=("$analysis_python" -m spark_jobs.timeout_exec)
fi
event_uri="$("$analysis_python" -c 'import pathlib,sys; print(pathlib.Path(sys.argv[1]).as_uri())' "$work/events")"
export EDGE_GIT_COMMIT="$(git rev-parse --verify HEAD 2>/dev/null || true)"
for attempt in 1 2; do
    telemetry_opts=()
    telemetry_file=""
    if [[ "${EDGE_MEASURE_LOAD:-0}" == 1 ]]; then
        telemetry_dir="$work/telemetry-$(date +%s)-$$-$attempt"
        telemetry_opts=(--telemetry-dir "$telemetry_dir")
        telemetry_file="$telemetry_dir/telemetry.json"
    fi
    attempt_output="$work/attempt-$(date +%s)-$$-$attempt"
    started="$(date +%s)"
    start_load="$("$analysis_python" -c 'import os; print(os.getloadavg()[0])')"
    if "${timed[@]}" --kill-after=20 "${telemetry_opts[@]}" "$timeout_s" spark-submit --master "$master" \
        --driver-memory "${EDGE_DRIVER_MEMORY:-1g}" --executor-memory "${EDGE_EXECUTOR_MEMORY:-1g}" \
        --total-executor-cores "$executors" --executor-cores 1 \
        --conf "spark.eventLog.enabled=true" --conf "spark.eventLog.dir=$event_uri" \
        --conf "spark.eventLog.compress=false" \
        --py-files "$archive" "$root/spark_jobs/sweep.py" --exp "$experiment" \
        --out "$attempt_output" --meta-dir "$work/runs_meta" --started-unix "$started" --start-load-1m "$start_load" \
        --executors "$executors" --cores 1 --layout "$layout" >"$work/submit-$attempt.log" 2>&1; then
        break
    else
        code="$?"
        if [[ "$attempt" -eq 2 || "$code" != 124 && "$code" != 137 ]]; then
            tail -30 "$work/submit-$attempt.log" >&2; exit "$code"
        fi
    fi
done
meta=""
for candidate in "$work/runs_meta/"*.json; do
    if [[ -f "$candidate" ]]; then meta="$candidate"; fi
done
[[ -n "$meta" ]]
app="$(basename "$meta" .json)"
event="$work/events/$app"
if [[ ! -e "$event" ]]; then event="$work/events/eventlog_v2_$app"; fi
"$analysis_python" -m spark_jobs.collect_metrics --event "$event" --meta "$meta" \
    --parquet "$attempt_output" --telemetry "$telemetry_file" --mode "$mode" --rep "$rep" --out "$work/metrics.json"
"$analysis_python" - "$work/metrics.json" <<'PY'
import json
from pathlib import Path
import sys

row = json.loads(Path(sys.argv[1]).read_text())
if row["task_max_over_median"] > 2:
    print("Task skew above 2x with layout {}. Retain this sample and benchmark a finer "
          "interleaved or hash layout in a separate output directory.".format(row["layout"]))
if row["E"] != row["observed_executors"]:
    raise SystemExit("Observed executor count differs from requested count")
PY
