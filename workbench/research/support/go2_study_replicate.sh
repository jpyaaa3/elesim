#!/bin/bash
# Read-only local follow-up for two already submitted pairs. No GPU submissions.
set -euo pipefail
root=workbench/evidence/generated/go2-robust-1216g1
exec 8>"$root/checks/replicate.lock"
flock -n 8 || exit 31
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/payload/runtime/docker/sim/app:$PWD/payload/runtime/common/protocol:$PWD"
status=0
for job in xb01 xc03; do
    if [[ $job == xb01 ]]; then group=brake-first; else group=second; fi
    echo "WAIT $job $(date -Is)"
    while tmux has-session -t "=go2-local-$job" 2>/dev/null; do sleep 60; done
    rc="$root/logs/$job-collect.rc"
    if [[ -f "$rc" && $(cat "$rc") == 0 ]] &&
        python3 -B -m workbench.research.analysis.go2_robust_public_replicate "$root" "$group"; then
        echo "CHECKED $job $(date -Is)"
    else
        echo "REVIEW $job $(date -Is)"
        status=1
    fi
done
exit "$status"
