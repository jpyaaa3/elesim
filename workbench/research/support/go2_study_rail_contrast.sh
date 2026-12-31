#!/bin/bash
# Local tmux companion. After both rail batches have been replayed, submit
# their fixed public comparison, then collect it. Never open a held-out draw.
set -euo pipefail
host=hckang@100.74.222.24
root=workbench/evidence/generated/go2-robust-1216g1
support=workbench/research/support
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/payload/runtime/docker/sim/app:$PWD/payload/runtime/common/protocol:$PWD"
exec 8>"$root/checks/rail-contrast.lock"
flock -n 8 || exit 31
while tmux has-session -t "=go2-local-ra01" 2>/dev/null; do sleep 45; done
[[ $(cat "$root/logs/ra01-collect.rc") == 0 ]]
for job in ra01 ra02; do
    (cd "$root/$job"; sha256sum --quiet -c checks/inputs.sha256; sha256sum --quiet -c "logs/$job.outputs")
done
jobs=(ra03)
python3 -B -m workbench.research.support.go2_study_stage "${jobs[@]}"
for j in "${jobs[@]}"; do
    (cd "$root/$j"; sha256sum -c --quiet checks/inputs.sha256)
done
tar cf - -C "$support" go2_study_queue.sh -C "$PWD/$root" "${jobs[@]}" |
ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=10 \
    -o 'ProxyCommand=python3 -m workbench.research.support.ssh_mss_proxy %h %p' "$host" '
set -eu
umask 077
cd ~/ws/newsim/diagnostics/go2-repair-robust-1216g1
for j in ra03; do test ! -e "$j"; done
mkdir queue-ra03
tar xf - -C queue-ra03
for j in ra03; do
    (cd queue-ra03/"$j"; sha256sum --quiet -c checks/inputs.sha256)
    mv -T queue-ra03/"$j" "$j"
done
tmux new-session -d -s go2-study-ra03 "bash queue-ra03/go2_study_queue.sh ra03 >logs/study-ra03.log 2>&1;echo \$? > logs/study-ra03.rc"
'
bash "$support/go2_study_collect.sh" "$host" "${jobs[@]}"
