#!/bin/bash
# Local tmux companion. After both GPU1 branches have been replayed, submit
# their fixed public comparison, then collect it. Never open a held-out draw.
set -euo pipefail
host=hckang@100.74.222.24
root=workbench/evidence/generated/go2-robust-1216g1
support=workbench/research/support
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/payload/runtime/docker/sim/app:$PWD/payload/runtime/common/protocol:$PWD"
bash "$support/go2_study_collect.sh" "$host" xc03 xc04
jobs=(xe05 xe06 xe07 xe08)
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
for j in xe05 xe06 xe07 xe08; do test ! -e "$j"; done
mkdir queue-xe05
tar xf - -C queue-xe05
for j in xe05 xe06 xe07 xe08; do
    (cd queue-xe05/"$j"; sha256sum --quiet -c checks/inputs.sha256)
    mv -T queue-xe05/"$j" "$j"
done
tmux new-session -d -s go2-study-xe05 "bash queue-xe05/go2_study_queue.sh xe05 xe06 xe07 xe08 >logs/study-xe05.log 2>&1;echo \$? > logs/study-xe05.rc"
'
bash "$support/go2_study_collect.sh" "$host" "${jobs[@]}"
