#!/bin/bash
# Independent read-only analysis once the full second seed has been replayed.
set -euo pipefail
root="$PWD/workbench/evidence/generated/go2-robust-1216g1"
exec 8>"$root/checks/walk-support.lock"
flock -n 8 || exit 31
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/payload/runtime/docker/sim/app:$PWD/payload/runtime/common/protocol:$PWD"
until grep -q '^REPLAYED xc04 ' "$root/logs/xc03-collect.log"; do
    [[ ! -f "$root/logs/xc03-collect.rc" ]] || exit 32
    sleep 60
done
cd local/go2-1216-audit
python3 -B -m workbench.research.analysis.go2_robust_walk_support "$root/xc03" "$root/xc04"
