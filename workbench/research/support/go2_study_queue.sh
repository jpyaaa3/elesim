#!/bin/bash
# Detached, finite development queue. One tmux worker per submission, with a
# shared GPU1 experiment lock and no dependence on a client SSH connection.
set -euo pipefail
umask 077
[[ $PWD == "$HOME"/ws/newsim/diagnostics/go2-repair-robust-1216g1 && $# -gt 0 ]]
for job in "$@"; do
    [[ $job =~ ^[a-z]{2}[0-9]{2}$ && ! -L $job && -d $job/checks ]]
done
verify_outputs() {
        grep -q "^END $job 0 " logs/queue
        python3 - "$job" <<'PY'
import json,sys
from pathlib import Path
expected="c8f4e94c3de456d17575b8ae010d985cb19c429b103a05772fa476cf3b42b565"
job=sys.argv[1]
lines=Path("logs",job+".log").read_text().splitlines()
if job in ("gh17","gh18","gh19","gh20","gh21","gh22"):
    pins=[json.JSONDecoder().raw_decode(line.removeprefix("TRANSFER_SETUP "))[0]
          for line in lines if line.startswith("TRANSFER_SETUP ")]
    configs=[row["/opt/elesim/config/config.yaml"] for row in pins]
else:
    configs=[line.removeprefix("CONFIG_SHA256 ") for line in lines if line.startswith("CONFIG_SHA256 ")]
if configs != [expected]:
    raise SystemExit("unverified study configuration")
plan=json.loads(Path('plans',sys.argv[1]+'.json').read_text())
if not plan or not any(Path('results').glob('*.npz')):
    raise SystemExit('no physical output')
if not any('train_block' in row for row in plan):
    names=[row['name'] for row in plan]
    if len(set(names))!=len(names) or any(not Path('results',n+'.npz').is_file() for n in names):
        raise SystemExit('incomplete output')
PY
        sha256sum results/* > "logs/$job.outputs"
        echo "COLLECT $job $(date -Is)"
}

# Resume the audit of an already finished cold-start trial without starting physics.
if [[ ${1} == gh17 && $# == 1 && -f gh17/logs/queue ]]; then
    job=gh17
    cd "$job"
    [[ ! -e logs/gh17.outputs ]]
    sha256sum --check --quiet checks/inputs.sha256
    verify_outputs
    exit 0
fi
exec 8>.study-gpu1.lock
flock 8
for job in "$@"; do
    (
        cd "$job"
        mkdir -p logs results
        [[ ! -e logs/queue && -z $(ls -A results) ]] || exit 42
        echo "$BASHPID" > logs/pid
        sha256sum --check --quiet checks/inputs.sha256
        [[ $(df --output=avail -B1 . | tail -1) -gt 4294967296 ]]
        case "$job" in
            gh17|gh18) run=(go2_robust_handover_prime.py --plan "/trial/plans/$job.json" --out /out) ;;
            hd01) run=(go2_robust_hold_policy.py --boot --plan "/trial/plans/$job.json") ;;
            ra04) run=(go2_robust_brake_sweep.py --boot --plan "/trial/plans/$job.json") ;;
            ra01|ra02|ra03|ra05) run=(go2_robust_rail.py --boot --plan "/trial/plans/$job.json") ;;
            zm01) run=(go2_robust_plate_probe.py --boot --plan "/trial/plans/$job.json") ;;
            gh22) run=(go2_robust_handover_fused_measured.py --plan "/trial/plans/$job.json" --out /out) ;;
            gh21) run=(go2_robust_handover_submit.py --plan "/trial/plans/$job.json" --out /out) ;;
            gh20) run=(go2_robust_handover_yaw.py --plan "/trial/plans/$job.json" --out /out) ;;
            gh19) run=(go2_robust_handover_gains.py --plan "/trial/plans/$job.json" --out /out) ;;
            *) run=(go2_compound_trial.py --boot --plan "/trial/plans/$job.json") ;;
        esac
        bash go2_repair_gpu.sh "$job" "${run[@]}" > "logs/$job.log" 2>&1
        verify_outputs
    )
done
