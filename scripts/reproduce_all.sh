#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python="${EDGE_ANALYSIS_PYTHON:-python3}"
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
case "${1:-}" in
    ""|--existing) ;;
    --tiny)
        suite_id="${EDGE_RUN_ID:-tiny-repro-$(date +%s)-$$}"
        case "$suite_id" in *[!A-Za-z0-9._-]*) echo "Invalid EDGE_RUN_ID" >&2; exit 2 ;; esac
        container="${EDGE_MASTER_CONTAINER:-docker-spark_master_1}"
        scratch="$(mktemp -d)"
        trap 'rm -rf "$scratch"' EXIT
        make trace-fallback PYTHON="$python"
        for experiment in experiments/tiny_{E1,E2,E3,E4,E5,E6,B1,B2,B3}.json; do
            name="$(basename "$experiment" .json)"
            export EDGE_RUN_ID="$suite_id-$name" EDGE_EXPERIMENT="$name.json"
            work="/tmp/data/edge/$EDGE_RUN_ID"
            local_run="$scratch/$name"
            mkdir -p "$local_run"
            "$python" -m edgesim.cli sweep --serial "$experiment" > "$local_run/serial.jsonl"
            if [[ "$name" == tiny_E5 ]]; then
                docker exec "$container" mkdir -p "$work"
                COPYFILE_DISABLE=1 tar -cf - "data/processed/synthetic_random_walk" |
                    docker exec -i -w "$work" "$container" tar -xf -
            fi
            for pass in 1 2; do
                ./cluster/docker/submit.sh --data-root "$work"
            done
            docker exec -e "PYTHONPATH=$work/dist/edgesim.zip" -e OPENBLAS_NUM_THREADS=1 \
                -w "$work" "$container" python3 -m edgesim.cli sweep --serial "$experiment" > "$local_run/course.jsonl"
            docker exec -w "$work" "$container" tar --format=ustar --exclude='._*' -cf - \
                "results" "runs_meta" "events" |
                COPYFILE_DISABLE=1 tar -xf - -C "$local_run"
            "$python" - "$local_run" "$name" <<'PY'
import json
import math
from pathlib import Path
import sys

import pyarrow.parquet as pq

root = Path(sys.argv[1])
def load_serial(filename):
    with (root / filename).open() as stream:
        return {row["config_id"]: row for row in map(json.loads, stream)}

def matches(row, reference):
    return (row["n_migrations"] == reference["n_migrations"]
            and math.isclose(row["total_cost"], reference["total_cost"], rel_tol=1e-9, abs_tol=1e-9))

serial = load_serial("course.jsonl")
native = load_serial("serial.jsonl")
rows = pq.read_table(root / "results").to_pylist()
assert len(rows) == len(serial) and {row["config_id"] for row in rows} == serial.keys() == native.keys()
differences = []
for row in rows:
    expected = serial[row["config_id"]]
    mac = native[row["config_id"]]
    assert row["status"] == expected["status"] == mac["status"] == "ok", row
    assert all(row[key] == expected[key] == mac[key] for key in ("path_seed", "policy_seed")), row
    assert matches(row, expected), (row, expected)
    if not matches(row, mac):
        differences.append(row["config_id"])
metadata = [json.loads(file.read_text()) for file in (root / "runs_meta").glob("*.json")]
assert sorted(run["written"] for run in metadata) == [0, len(serial)]
assert all((root / "events" / run["application_id"]).is_file() for run in metadata)
print("{}: {} course serial/Parquet rows matched, 0 rows appended on resume, 2 event logs; "
      "{} native/course cost or migration differences".format(sys.argv[2], len(rows), len(differences)))
if differences:
    print("Native/course differing config IDs: " + ", ".join(sorted(differences)))
PY
        done
        exit 0
        ;;
    *) echo "Usage: $0 [--existing|--tiny]" >&2; exit 2 ;;
esac
if [[ "${1:-}" != --existing ]]; then
    mkdir -p "results"
    make phase2 traces-sf PYTHON="$python"
    "$python" -m analysis.e5_cohorts
    "$python" -m analysis.e5_revised
    "$python" -m analysis.e5_low_rho
    "$python" -m analysis.audit_sf_capacity
    "$python" -m analysis.audit_joint_capacity
    "$python" -m analysis.run_e3_v2
    "$python" -m edgesim.cli sweep --serial "experiments/E4.json" >"results/E4_local.jsonl"
    "$python" -m analysis.e5_revised --hard-cap 1 --cohorts "results/E5_revision/cohorts" --out "results/v2/E5"
    make zip
    export PYSPARK_PYTHON="$("$python" -c 'import sys; print(sys.executable)')"
    export SPARK_LOCAL_IP="${SPARK_LOCAL_IP:-127.0.0.1}"
    spark="$(dirname "$PYSPARK_PYTHON")/spark-submit"
    mkdir -p "results/v2/E6/events"
    event_uri="$("$python" -c 'from pathlib import Path; print(Path("results/v2/E6/events").resolve().as_uri())')"
    for attempt in 1 2; do
        if "$python" -m spark_jobs.timeout_exec --kill-after=20 1800 "$spark" --master 'local[4]' \
            --driver-memory 2g --conf "spark.eventLog.enabled=true" --conf "spark.eventLog.dir=$event_uri" \
            --py-files "dist/edgesim.zip" "spark_jobs/sweep.py" --exp "experiments/E6_v2.json" \
            --out "results/v2/E6/parquet" --meta-dir "results/v2/E6/runs_meta" --cores 4 --resume; then
            break
        else
            code="$?"
            if [[ "$attempt" -eq 2 || "$code" -ne 124 ]]; then exit "$code"; fi
        fi
    done
fi
make figs-phase4 demo PYTHON="$python"
"$python" -m analysis.write_v2_summary
if [[ -f "bench/mac_validated/speedup_table.csv" ]]; then
    "$python" -m analysis.make_mac_scaling
fi
