#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/payload/runtime/docker/sim/app:$PWD" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
py="$HOME/miniconda3/envs/elesim-rl/bin/python"
if [[ ${1:-} == preview ]]; then
    sha256sum -c --quiet pins
    "$py" go2_study_relay.py preview
    exit
fi
[[ "$PWD" == "$HOME/ws/newsim/diagnostics/go2-repair-robust-1216g1/relay-us01" ]]
exec 7>run.lock
flock -n 7
for job in ur03 ur04; do
    until grep -q "^COLLECT $job " ../logs/study-ur01.log; do
        test ! -e ../logs/study-ur01.rc
        tmux has-session -t '=go2-study-ur01'
        sleep 4
    done
    "$py" go2_study_relay.py retain "$job"
    echo "RETAIN $job $(date -Is)"
done
"$py" go2_study_relay.py register
cd ..
tmux new-session -d -s go2-study-us01 'bash queue-us01/go2_study_queue.sh us01 us02 us03 us04 >logs/study-us01.log 2>&1;echo $? >logs/study-us01.rc'
tmux has-session -t '=go2-study-us01'
echo "SUBMITTED $(date -Is)"
cd relay-us01
"$py" go2_study_relay.py release
