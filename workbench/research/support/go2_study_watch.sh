#!/bin/bash
# Guard the local collectors only. This process never submits a simulation.
set -euo pipefail
root=workbench/evidence/generated/go2-robust-1216g1
exec 8>"$root/checks/watch.lock"
flock -n 8 || exit 31
watch_queue() {
    local key=$1 rc="$root/logs/$1-collect.rc"
    while tmux has-session -t "=go2-local-$key" 2>/dev/null; do sleep 45; done
    if [[ ! -f "$rc" || $(cat "$rc") != 0 ]]; then
        echo "RECHECK $key $(date -Is)"
        bash workbench/research/support/go2_study_collect.sh hckang@100.74.222.24 "$@" || return 1
    fi
    echo "CHECKED $key $(date -Is)"
}
rc=0
for job in jg19 xp01 xp02; do
    (set -e; watch_queue "$job") || rc=1
done
if watch_queue xf01 xf02 xf03; then
    python3 -B -m workbench.research.analysis.go2_robust_public_summary "$root" aligned
else
    rc=1
fi
watch_queue jg20 || rc=1
while tmux has-session -t '=go2-local-xb01' 2>/dev/null; do sleep 60; done
if [[ -f "$root/logs/xb01-collect.rc" && $(cat "$root/logs/xb01-collect.rc") == 0 ]]; then
    python3 -B -m workbench.research.analysis.go2_robust_public_summary "$root" brake-first
else
    echo "REVIEW XB training, replay and public comparison before any resubmission"
    rc=1
fi
exit "$rc"
