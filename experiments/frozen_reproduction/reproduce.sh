#!/usr/bin/env bash
# Run from a checkout containing the v0.18 import. Select the interpreter with PYTHON.
set -euo pipefail

if [ "$#" -ne 1 ]; then
    echo "Usage: bash reproduce.sh NEW_OUTPUT_DIRECTORY" >&2
    exit 2
fi
source_tree=$(git rev-parse --show-toplevel)
script_dir=$(cd "$(dirname "$0")" && pwd)
revision=882e6f8402833e560ae31e9405e60034cebec4c2
python=$(command -v "${PYTHON:-python3}")
mkdir "$1"
out=$(cd "$1" && pwd)
mkdir "$out/work" "$out/evidence"
git -C "$source_tree" archive "$revision" | tar -x -C "$out/work"
cd "$out/work"
mv results "$out/archive_results"
mkdir results

unset PYTHONPATH PYTHONOPTIMIZE
export PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
nice -n 10 "$python" - <<'PY' > "$out/evidence/environment.json"
import json, platform, sys
import numpy, pytest, scipy
from experiment import check_freeze
check_freeze()
versions = {"python": platform.python_version(), "numpy": numpy.__version__,
            "scipy": scipy.__version__, "pytest": pytest.__version__}
expected = {"python": "3.13.5", "numpy": "2.3.5", "scipy": "1.17.0", "pytest": "9.0.2"}
assert versions == expected, versions
print(json.dumps({**versions, "python_build": sys.version, "system": platform.system(),
                  "kernel": platform.release(), "machine": platform.machine(),
                  "libc": platform.libc_ver(), "workers": 2, "thread_limit": 1,
                  "nice_increment": 10, "freeze_verified": True}, indent=2))
PY
test_rc=0
nice -n 10 "$python" -m pytest -p no:cacheprovider -q tests > "$out/pytest.log" 2>&1 || test_rc=$?
tail -n 1 "$out/pytest.log" > "$out/evidence/pytest-summary.txt"
nice -n 10 "$python" -u experiment.py --run --workers 2 > "$out/panel.log"
cp results/completion.json "$out/evidence/"
nice -n 10 "$python" "$script_dir/compare.py" "$out" > "$out/comparison.log"
nice -n 10 "$python" -u audit.py > "$out/audit.log"
cp results/trace_audit.json "$out/evidence/"
exit "$test_rc"
