#!/bin/bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/payload/runtime/docker/sim/app:$PWD/payload/runtime/common/protocol:$PWD"
root=$PWD/workbench/evidence/generated/go2-robust-1216g1
exec 9>"$root/checks/timing-fit.lock"
flock -n 9 || exit 31
cd local/go2-1216-audit
echo "Waiting for cross-seed checks $(date -Is)"
until test -s "$root/checks/transfer-refit-ur.json"; do
    if grep -q "^REVIEW " "$root/logs/ur01-collect.log" || grep -q 'Traceback' "$root/logs/transfer-credit.log"; then
        echo 'Upstream verification needs review'
        exit 1
    fi
    sleep 45
done
python3 -m workbench.research.analysis.go2_robust_timing_fit "$root"
