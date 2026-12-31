#!/bin/bash
set -euo pipefail
root=$PWD/workbench/evidence/generated/go2-robust-1216g1
exec 9>"$root/checks/brake-contrast.lock"
flock -n 9 || exit 31
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/payload/runtime/docker/sim/app:$PWD/payload/runtime/common/protocol:$PWD"
for j in uw01 ug01; do
    echo "WAIT $j $(date -Is)"
    until [[ -s "$root/logs/$j-collect.rc" ]]; do
        tmux has-session -t "=go2-local-$j" || exit 33
        sleep 45
    done
    [[ $(cat "$root/logs/$j-collect.rc") == 0 ]]
done
python3 -B -m workbench.research.analysis.go2_robust_brake_counterfactual "$root"
