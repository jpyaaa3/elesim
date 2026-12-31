#!/bin/bash
# Independent report only. No changes to the GPU queue or fitted checkpoints.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/payload/runtime/docker/sim/app:$PWD/payload/runtime/common/protocol:$PWD"
root=$PWD/workbench/evidence/generated/go2-robust-1216g1
audit=$PWD/local/go2-1216-audit
exec 9>"$root/checks/transfer-credit.lock"
flock -n 9 || exit 31
cd "$audit"
for seed in 1 2; do
    first=ur0$((2*seed-1))
    second=ur0$((2*seed))
    echo "Waiting for $second $(date -Is)"
    until grep -q "^REPLAYED $second " "$root/logs/ur01-collect.log"; do
        if [[ -f "$root/logs/ur01-collect.rc" ]] || grep -q "^REVIEW $second " "$root/logs/ur01-collect.log"; then
            echo "Missing matched validation for $second"
            exit 1
        fi
        sleep 45
    done
    for job in "$first" "$second"; do
        (cd "$root/$job"; sha256sum --quiet -c checks/inputs.sha256; sha256sum --quiet -c "logs/$job.outputs")
    done
    python3 -m workbench.research.analysis.go2_robust_transfer_credit "$root/$first" "$root/$second"
done
python3 -m workbench.research.analysis.go2_robust_transfer_refit "$root" ur
