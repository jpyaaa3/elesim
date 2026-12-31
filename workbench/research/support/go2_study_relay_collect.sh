#!/bin/bash
# Only the server may submit US. Rebuild the identical inputs independently
# on the local side, then collect once all four remote manifests match.
set -euo pipefail
root=workbench/evidence/generated/go2-robust-1216g1
support=workbench/research/support
host=hckang@100.74.222.24
exec 8>"$root/checks/repeat.lock"
flock -n 8 || exit 31
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/payload/runtime/docker/sim/app:$PWD/payload/runtime/common/protocol:$PWD"
jobs=(us01 us02 us03 us04)
echo "RELAY WAIT $(date -Is)"
until [[ -s "$root/logs/ur01-collect.rc" ]]; do
    tmux has-session -t '=go2-local-ur01' || exit 33
    sleep 30
done
[[ $(cat "$root/logs/ur01-collect.rc") == 0 ]]
for j in ur01 ur02 ur03 ur04; do
    (cd "$root/$j"; sha256sum --quiet -c "logs/$j.outputs"; test -s checks/repeat-prefix.json; test -s checks/training.json)
done
python3 -B -m workbench.research.support.go2_study_stage "${jobs[@]}"
expected=$(cd "$root"; sha256sum us0{1,2,3,4}/checks/inputs.sha256)
while :; do
    state=$(ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=10 \
        -o 'ProxyCommand=python3 -m workbench.research.support.ssh_mss_proxy %h %p' "$host" '
        cd ~/ws/newsim/diagnostics/go2-repair-robust-1216g1 || exit 1
        if grep -q "^SUBMITTED " logs/relay-us01.log; then
            sha256sum us0{1,2,3,4}/checks/inputs.sha256
        elif test -f logs/relay-us01.rc; then echo failed
        elif tmux has-session -t "=go2-relay-us01"; then echo running
        else echo absent; fi') || state=unknown
    case "$state" in
        running|unknown) sleep 30 ;;
        failed|absent) echo "relay $state"; exit 32 ;;
        *) [[ "$state" == "$expected" ]] || { echo "Manifest mismatch $state";exit 34; };break ;;
    esac
done
echo "RELAY MATCH $(date -Is)"
bash "$support/go2_study_collect.sh" "$host" "${jobs[@]}"
