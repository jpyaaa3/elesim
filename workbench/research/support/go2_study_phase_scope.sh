#!/bin/bash
# Read only matched public phase data after the registered replay and ledger.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/payload/runtime/docker/sim/app:$PWD/payload/runtime/common/protocol:$PWD"
root=$PWD/workbench/evidence/generated/go2-robust-1216g1
exec 9>"$root/checks/phase-scope.lock"
flock -n 9 || exit 31
for seed in 1 2; do
    first=zq0$((2*seed-1))
    second=zq0$((2*seed))
    for job in "$first" "$second"; do
        until grep -q "^$job Counter" "$root/logs/phase-credit.log" &&
              grep -q "^PREDICTED $job " "$root/logs/public-prefix.log"; do
            if [[ -f "$root/logs/phase-credit.rc" && -f "$root/logs/public-prefix.rc" ]]; then
                echo "Incomplete evidence for $job"
                exit 1
            fi
            sleep 45
        done
        (cd "$root/$job"; sha256sum -c --quiet checks/inputs.sha256; sha256sum -c --quiet "logs/$job.outputs")
    done
    echo "Audit $first $second $(date -Is)"
    python3 -B -m workbench.research.analysis.go2_robust_phase_exposure "$root/$first" "$root/$second"
    python3 -B -m workbench.research.analysis.go2_robust_phase_generalization "$root/$first" "$root/$second"
    python3 -B -m workbench.research.analysis.go2_robust_phase_scope "$root" "phase$seed"
    python3 -B -m workbench.research.analysis.go2_robust_scoped_placement "$root" "phase$seed"
    echo "Audited phase$seed $(date -Is)"
done
