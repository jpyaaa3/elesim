#!/bin/bash
# Local diagnostic on completed, independently scored inputs. No GPU submissions.
set -euo pipefail
root=workbench/evidence/generated/go2-robust-1216g1
exec 8>"$root/checks/turn-warning.lock"
flock -n 8 || exit 31
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/payload/runtime/docker/sim/app:$PWD/payload/runtime/common/protocol:$PWD"
declare -A waiting=([xc04]=xc03 [xe08]=xc03 [xv04]=xb01 [xv08]=refit)
rc=0
while (( ${#waiting[@]} )); do
    for job in "${!waiting[@]}"; do
        log="$root/logs/${waiting[$job]}-collect"
        if grep -q "^REPLAYED $job " "$log.log"; then
            jobs=("$job")
            if [[ $job == xc04 ]]; then jobs=(xc03 xc04); fi
            for j in "${jobs[@]}"; do
                if python3 -B -m workbench.research.analysis.go2_robust_turn_warning "$root/$j"; then
                    echo "CHECKED $j $(date -Is)"
                else
                    echo "REVIEW $j $(date -Is)"
                    rc=1
                fi
            done
        elif [[ -f "$log.rc" ]] || grep -q "^REVIEW $job " "$log.log"; then
            echo "NO AUDIT $job $(date -Is)"
            rc=1
        else
            continue
        fi
        unset 'waiting[$job]'
    done
    if (( ${#waiting[@]} )); then sleep 60; fi
done
exit "$rc"
