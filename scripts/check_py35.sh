#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

container="${EDGE_MASTER_CONTAINER:-docker-spark_master_1}"
remote=$(docker exec "$container" mktemp -d "/tmp/ecplus-py35.XXXXXX")
trap 'docker exec "$container" rm -rf "$remote" >"/dev/null" || true' EXIT
sources=("edgesim/"*.py "tests/tier_a/"*.py "tests/run_tier_a_smoke.py" "requirements-tierA.txt")
if [[ -d "spark_jobs" ]]; then
    while IFS= read -r -d '' file; do sources+=("$file"); done \
        < <(find "spark_jobs" -name '*.py' -type f -print0)
fi
COPYFILE_DISABLE=1 tar --format=ustar -cf - "${sources[@]}" |
    docker exec -i -w "$remote" "$container" tar -xf -

docker exec -w "$remote" "$container" python3 -c \
    'import sys; assert sys.version_info[:2] == (3, 5), sys.version; print(sys.version.split()[0])'
docker exec -w "$remote" "$container" sh -ec '
    for directory in "edgesim" "spark_jobs" "tests"; do
        if [ -d "$directory" ]; then
            find "$directory" -name "*.py" -type f -exec python3 -m py_compile {} +
        fi
    done
    python3 -c "import numpy; from distutils.version import LooseVersion as V; assert V(\"1.15\") <= V(numpy.__version__) < V(\"1.19\"), numpy.__version__; print(\"NumPy\", numpy.__version__)"
    if ! python3 -c "import pytest" >"/dev/null" 2>&1; then
        if ! timeout 90 python3 -m pip install --retries 0 --timeout 15 --target "$PWD/.test-deps" "pytest<6.2"; then
            echo "pytest unavailable in the container; running plain-assert smoke tests"
            python3 "tests/run_tier_a_smoke.py"
            exit 0
        fi
        export PYTHONPATH="$PWD/.test-deps${PYTHONPATH:+:$PYTHONPATH}"
    fi
    python3 -m pytest -q "tests/tier_a"
'
