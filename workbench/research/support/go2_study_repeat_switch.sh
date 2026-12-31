#!/bin/bash
# Only consumes audited public replays and training pairs.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/payload/runtime/docker/sim/app:$PWD/payload/runtime/common/protocol:$PWD"
root=$PWD/workbench/evidence/generated/go2-robust-1216g1
exec 9>"$root/checks/repeat-switch.lock"
flock -n 9 || exit 31
cd local/go2-1216-audit
for job in ur01 ur02 ur03 ur04; do
    echo "Waiting for $job $(date -Is)"
    until test -s "$root/$job/checks/transfer-credit.json"; do
        if grep -q "^REVIEW " "$root/logs/ur01-collect.log" || grep -q 'Traceback' "$root/logs/transfer-credit.log"; then
            echo 'Upstream verification needs review'
            exit 1
        fi
        sleep 45
    done
    (cd "$root/$job"; sha256sum --quiet -c checks/inputs.sha256; sha256sum --quiet -c "logs/$job.outputs")
    python3 -m workbench.research.analysis.go2_robust_transfer_influence "$root/$job" transfer-credit.json
    if [[ "$job" == ur02 ]]; then
        python3 -m workbench.research.analysis.go2_robust_repeat_switch "$root/cr02" --refit
    fi
done
