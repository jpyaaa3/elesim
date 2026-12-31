#!/bin/bash
# Local diagnostic only. No GPU dispatch or admission decisions.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/payload/runtime/docker/sim/app:$PWD/payload/runtime/common/protocol:$PWD"
root=$PWD/workbench/evidence/generated/go2-robust-1216g1
exec 9>"$root/checks/joint-fit.lock"
flock -n 9 || exit 31
for pair in 1 2; do
    job=ur0$((pair*2))
    echo "WAIT $job $(date -Is)"
    until grep -q "^REPLAYED $job " "$root/logs/ur01-collect.log"; do
        if [[ -e "$root/logs/ur01-collect.rc" ]] || grep -q "^REVIEW " "$root/logs/ur01-collect.log"; then
            echo "Missing validated training pair $pair"
            exit 1
        fi
        sleep 30
    done
    python3 -m workbench.research.analysis.go2_robust_joint_fit "$root" --pair "$pair"
    echo "DONE $job $(date -Is)"
done
