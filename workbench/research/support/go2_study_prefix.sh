#!/bin/bash
# Local read-only replay of public observations before the new physical comparison.
set -euo pipefail
root=workbench/evidence/generated/go2-robust-1216g1
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/payload/runtime/docker/sim/app:$PWD/payload/runtime/common/protocol:$PWD"
exec 8>"$root/checks/public-prefix.lock"
flock -n 8 || exit 31
for branch in phase settle; do
    case "$branch" in
        phase) prefix=zq ;;
        settle) prefix=zt ;;
    esac
    queue=${prefix}01
    for i in 1 2 3 4; do
        job=${prefix}0$i
        echo "WAIT $job $(date -Is)"
        until grep -q "^VERIFIED $job " "$root/logs/$queue-collect.log"; do
            if [[ -s "$root/logs/$queue-collect.rc" ]]; then exit 32; fi
            sleep 45
        done
        (cd "$root/$job"; sha256sum --quiet -c checks/inputs.sha256; sha256sum --quiet -c "logs/$job.outputs")
        group=$branch$(((i+1)/2))
        if (( i%2 )); then role=dr; else role=nominal; fi
        python3 -B -m workbench.research.analysis.go2_robust_refit_prefix "$root" "$group" "$role"
        echo "PREDICTED $job $(date -Is)"
    done
done
