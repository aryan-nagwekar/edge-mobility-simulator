#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$root"
container="${EDGE_MASTER_CONTAINER:-docker-spark_master_1}"
destination="/tmp/data/edge"
run_id="${EDGE_RUN_ID:-phase3-tiny}"
case "$run_id" in ''|*[!A-Za-z0-9._-]*) echo "Invalid EDGE_RUN_ID" >&2; exit 2;; esac
work="$destination/$run_id"
experiment="${EDGE_EXPERIMENT:-tiny_E1.json}"
app_mode="${EDGE_SPARK_MASTER:-spark://master:7077}"
commit="$(git rev-parse --verify HEAD 2>/dev/null || true)"
make zip
docker exec "$container" mkdir -p "$work/events" "$work/runs_meta"
COPYFILE_DISABLE=1 tar --format=ustar -cf - "dist/edgesim.zip" "spark_jobs/sweep.py" "experiments/$experiment" |
    docker exec -i -w "$work" "$container" tar -xf -
for attempt in 1 2; do
    started="$(date +%s)"
    if docker exec -e "EDGE_GIT_COMMIT=$commit" -e "PYSPARK_PYTHON=python3" \
        "$container" timeout --kill-after=20 "${EDGE_TIMEOUT_S:-1800}" spark-submit \
        --master "$app_mode" --driver-memory 1g --executor-memory 768m \
        --total-executor-cores 1 --executor-cores 1 --conf "spark.driver.host=master" \
        --conf "spark.eventLog.enabled=true" --conf "spark.eventLog.dir=file://$work/events" \
        --py-files "$work/dist/edgesim.zip" "$work/spark_jobs/sweep.py" \
        --exp "$work/experiments/$experiment" --out "$work/results" --meta-dir "$work/runs_meta" \
        --data-root "$destination" --started-unix "$started" --resume "$@"; then
        exit 0
    else
        code="$?"
        if [[ "$attempt" -eq 2 || "$code" != 124 && "$code" != 137 ]]; then exit "$code"; fi
    fi
    echo "spark-submit timed out; retrying once with --resume" >&2
done
