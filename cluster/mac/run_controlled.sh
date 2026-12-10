#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
out="${EDGE_CONTROLLED_BENCH_DIR:-bench/mac_validated}"
python="${EDGE_ANALYSIS_PYTHON:-python3}"
deadline=$((SECONDS + ${EDGE_AC_WAIT_S:-0}))
while true; do
    power_status="$(/usr/bin/pmset -g batt)"
    if [[ "${power_status%%$'\n'*}" == *"'AC Power'"* ]]; then break; fi
    if (( SECONDS >= deadline )); then
        printf '%s\n' "$power_status" >&2
        echo "Connect AC power before the controlled Mac benchmark." >&2
        exit 1
    fi
    sleep 15
done
mkdir -p "$out"
for basename in "B1-calibrated.json" "B1-calibrated.calibration.json"; do
    if [[ ! -f "$out/$basename" ]]; then
        cp "bench/mac/$basename" "$out/$basename"
    fi
done
/usr/bin/pmset -g batt >"$out/power_before.txt"
/bin/ps -A -o pcpu=,comm= | sort -nr | head -20 >"$out/processes_before.txt" || true
exec /usr/bin/caffeinate -i "$python" -m cluster.mac.standalone --out "$out" --mode full --require-ac
