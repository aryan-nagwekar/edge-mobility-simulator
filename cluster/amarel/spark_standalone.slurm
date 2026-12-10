#!/usr/bin/env bash
#SBATCH --job-name=ecplus-spark
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=5G
#SBATCH --time=02:30:00
set -euo pipefail
root="${EDGE_PROJECT_DIR:-$SLURM_SUBMIT_DIR}"
cd "$root"
module avail spark java python 2>&1 || true
if [[ -n "${EDGE_MODULES:-}" ]]; then
    read -r -a requested <<<"$EDGE_MODULES"
    module load "${requested[@]}"
fi
if [[ -n "${EDGE_ENV_ACTIVATE:-}" ]]; then source "$EDGE_ENV_ACTIVATE"; fi
command -v spark-class >/dev/null
command -v spark-submit >/dev/null
command -v timeout >/dev/null
export PYSPARK_PYTHON="${PYSPARK_PYTHON:-$(command -v python3)}"
export PYSPARK_DRIVER_PYTHON="${PYSPARK_DRIVER_PYTHON:-$PYSPARK_PYTHON}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mapfile -t nodes < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
count="${#nodes[@]}"
master="${nodes[0]}"
master_port="${EDGE_MASTER_PORT:-7077}"
ui_port="${EDGE_MASTER_UI_PORT:-8090}"
work="${EDGE_SLURM_RUN_DIR:?set EDGE_SLURM_RUN_DIR to an absolute shared path}/$SLURM_JOB_ID"
mkdir -p "$work/events" "$work/runs_meta"
export EDGE_SPARK_MASTER="spark://$master:$master_port"
export EDGE_GIT_COMMIT="$(git rev-parse --verify HEAD 2>/dev/null || true)"
make zip
master_pid=""
worker_step=""
cleanup() {
    if [[ -n "$worker_step" ]]; then kill "$worker_step" 2>/dev/null || true; fi
    if [[ -n "$master_pid" ]]; then kill "$master_pid" 2>/dev/null || true; fi
    if [[ -n "$worker_step" ]]; then wait "$worker_step" 2>/dev/null || true; fi
    if [[ -n "$master_pid" ]]; then wait "$master_pid" 2>/dev/null || true; fi
}
trap cleanup EXIT
trap 'exit 143' TERM INT
spark-class org.apache.spark.deploy.master.Master --host "$master" --port "$master_port" \
    --webui-port "$ui_port" >"$work/master.log" 2>&1 &
master_pid="$!"
srun --nodes="$count" --ntasks="$count" --ntasks-per-node=1 --cpus-per-task=1 \
    --output="$work/worker-%N.log" \
    spark-class org.apache.spark.deploy.worker.Worker --cores 1 --memory "${EDGE_WORKER_MEMORY:-2g}" \
    --webui-port 0 "$EDGE_SPARK_MASTER" &
worker_step="$!"
"$PYSPARK_DRIVER_PYTHON" - "$master" "$ui_port" "$count" <<'PY'
import json
import sys
import time
from urllib.request import urlopen

host, port, count = sys.argv[1:]
for _ in range(60):
    try:
        with urlopen("http://{}:{}/json/".format(host, port), timeout=2) as response:
            workers = json.load(response)["workers"]
        if sum(worker["state"] == "ALIVE" for worker in workers) >= int(count):
            break
    except (OSError, ValueError, KeyError):
        pass
    time.sleep(2)
else:
    raise SystemExit("Spark workers did not register before the startup deadline")
PY
if [[ "${1:-}" == bench ]]; then
    shift
    exec_mode="${1:?provide benchmark mode}"
    shift
    for rep in "$@"; do "$root/spark_jobs/bench.sh" "$exec_mode" "$count" "$rep"; done
else
    experiment="${1:?provide the absolute experiment JSON path}"
    output="${2:?provide the shared result output directory}"
    shift 2
    for attempt in 1 2; do
        started="$(date +%s)"
        if timeout --kill-after=20 "${EDGE_TIMEOUT_S:-7200}" spark-submit \
            --master "$EDGE_SPARK_MASTER" --driver-memory 1g --executor-memory 1g \
            --total-executor-cores "$count" --executor-cores 1 \
            --conf "spark.eventLog.enabled=true" --conf "spark.eventLog.dir=file://$work/events" \
            --conf "spark.eventLog.compress=false" --py-files "$root/dist/edgesim.zip" \
            "$root/spark_jobs/sweep.py" --exp "$experiment" --out "$output" \
            --meta-dir "$work/runs_meta" --executors "$count" --cores 1 \
            --started-unix "$started" --resume "$@"; then
            break
        else
            code="$?"
            if [[ "$attempt" -eq 2 || "$code" != 124 && "$code" != 137 ]]; then exit "$code"; fi
        fi
    done
fi
