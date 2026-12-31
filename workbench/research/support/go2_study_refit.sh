#!/bin/bash
# Local companion. Train the same public brake schedule on each verified V2
# actor, then compare both frozen V3 actors with V2. Never enter selection.
set -euo pipefail
root=workbench/evidence/generated/go2-robust-1216g1
support=workbench/research/support
host=hckang@100.74.222.24
mode=${1:-refit}
[[ "$mode" == refit || "$mode" == phase || "$mode" == settle || "$mode" == repeat ]]
exec 8>"$root/checks/$mode.lock"
flock -n 8 || exit 31
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/payload/runtime/docker/sim/app:$PWD/payload/runtime/common/protocol:$PWD"
submit_group() {
    local j
    case "$*" in
        "us01 us02 us03 us04"|"xr01 xr02"|"xv05 xv06 xv07 xv08"|"zv01 zv02 zv03 zv04 zv05 zv06 zv07 zv08"|"zu01 zu02 zu03 zu04 zu05 zu06 zu07 zu08") ;;
        *) return 42 ;;
    esac
    python3 -B -m workbench.research.support.go2_study_stage "$@"
    for j in "$@"; do
        (cd "$root/$j"; sha256sum -c --quiet checks/inputs.sha256)
    done
    tar cf - -C "$support" go2_study_queue.sh -C "$PWD/$root" "$@" |
    ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=10 \
        -o 'ProxyCommand=python3 -m workbench.research.support.ssh_mss_proxy %h %p' "$host" \
        "set -- $*;"'
set -eu
umask 077
cd ~/ws/newsim/diagnostics/go2-repair-robust-1216g1
for j in "$@"; do test ! -e "$j"; done
q=$1
mkdir "queue-$q"
tar xf - -C "queue-$q"
for j in "$@"; do
    (cd "queue-$q/$j"; sha256sum --quiet -c checks/inputs.sha256)
    mv -T "queue-$q/$j" "$j"
done
tmux new-session -d -s "go2-study-$q" "bash queue-$q/go2_study_queue.sh $* >logs/study-$q.log 2>&1;echo \$? > logs/study-$q.rc"
tmux has-session -t "go2-study-$q"
'
    echo "SUBMITTED $* $(date -Is)"
    bash "$support/go2_study_collect.sh" "$host" "$@"
}
if [[ $mode == repeat ]]; then
    echo "WAIT ur01 $(date -Is)"
    until [[ -s "$root/logs/ur01-collect.rc" ]]; do
        tmux has-session -t '=go2-local-ur01' || exit 33
        sleep 45
    done
    [[ $(cat "$root/logs/ur01-collect.rc") == 0 ]]
    for j in ur01 ur02 ur03 ur04; do
        (cd "$root/$j"; sha256sum --quiet -c "logs/$j.outputs"; test -s checks/repeat-prefix.json; test -s checks/training.json)
    done
    submit_group us01 us02 us03 us04
    exit 0
fi
if [[ $mode == phase || $mode == settle ]]; then
    if [[ $mode == settle ]]; then
        training=zt01
        check=settlement
        parents=(zt01 zt02 zt03 zt04)
        batches=(zu01 zu02 zu03 zu04 zu05 zu06 zu07 zu08)
    else
        training=zq01
        check=support
        parents=(zq01 zq02 zq03 zq04)
        batches=(zv01 zv02 zv03 zv04 zv05 zv06 zv07 zv08)
    fi
    echo "WAIT $training $(date -Is)"
    until [[ -s "$root/logs/$training-collect.rc" ]]; do
        tmux has-session -t "=go2-local-$training" || exit 33
        sleep 45
    done
    [[ $(cat "$root/logs/$training-collect.rc") == 0 ]]
    for j in "${parents[@]}"; do
        (cd "$root/$j"; sha256sum --quiet -c "logs/$j.outputs"; test -s "checks/$check.json"; test -s checks/training.json)
    done
    submit_group "${batches[@]}"
    for group in "${mode}1" "${mode}2"; do
        python3 -B -m workbench.research.analysis.go2_robust_public_replicate "$root" "$group"
        python3 -B -m workbench.research.analysis.go2_robust_refit_compare "$root" --group "$group"
    done
    exit 0
fi
# The parent collector submits the V2 physical comparison only after replaying
# both updates. Wait for its confirmed submission before reserving GPU1.
echo "WAIT paired V2 $(date -Is)"
until grep -q '^WAIT xv01 ' "$root/logs/xb01-collect.log"; do
    tmux has-session -t '=go2-local-xb01' || exit 33
    sleep 45
done
for j in xb01 xb02; do
    (cd "$root/$j"; sha256sum --quiet -c "logs/$j.outputs")
done
submit_group xr01 xr02
submit_group xv05 xv06 xv07 xv08
[[ $(cat "$root/logs/xb01-collect.rc") == 0 ]]
python3 -B -m workbench.research.analysis.go2_robust_public_replicate "$root" refit
python3 -B -m workbench.research.analysis.go2_robust_refit_compare "$root"
