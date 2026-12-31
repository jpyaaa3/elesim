#!/bin/bash
# Local companion for the 1216 GPU1 queue. No submissions, no automatic retry
# of motion after an observation failure. Run from the checkout root.
set -euo pipefail
host=${1:?SSH destination}
shift
remote=ws/newsim/diagnostics/go2-repair-robust-1216g1
root=$PWD/workbench/evidence/generated/go2-robust-1216g1
prior=$PWD/workbench/evidence/generated/go2-repair-1215g1
audit=$PWD/local/go2-1216-audit
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/payload/runtime/docker/sim/app:$PWD/payload/runtime/common/protocol:$PWD"
export RSYNC_RSH="ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=10 -o 'ProxyCommand=python3 -m workbench.research.support.ssh_mss_proxy %h %p'"
[[ $# -gt 0 ]]
rc=0
for j in "$@"; do
    case "$j" in
        hd01) command=(hold_study "$root/$j"); queue=hd01 ;;
        ye0[12]) command=(front_arc "$root/$j"); queue=ye01 ;;
        yr01) command=(rear_clock "$root/$j"); queue=yr01 ;;
        yd01) command=(clock_cross "$root/$j"); queue=yd01 ;;
        wc01|sc01) command=(shape_controls "$root/$j"); queue=wc01 ;;
        up01) command=(preload_probe "$root/$j"); queue=up01 ;;
        lu01|lu02) command=(axle_order "$root/$j"); queue=lu01 ;;
        lo01) command=(load_order "$root/$j"); queue=lo01 ;;
        sg0[124]) command=(shape_guard "$root/$j"); queue=sg01 ;;
        wi0[124]) command=(pair_width "$root/$j"); queue=wi01 ;;
        rn01) command=(brake_neighbours "$root/$j"); queue=rn01 ;;
        re01) command=(reverse_split "$root/$j"); queue=re01 ;;
        ra05) command=(rail_split "$root/$j"); queue=ra05 ;;
        ra04) command=(brake_sweep "$root/$j"); queue=ra04 ;;
        ra03) command=(rail_contrast "$root/$j"); queue=ra03 ;;
        ra01|ra02) command=(rail "$root/$j"); queue=ra01 ;;
        xs01|xs02) command=(safe_credit "$root/$j"); queue=xs01 ;;
        cr02) command=(switch_pair "$root/$j"); queue=$j ;;
        jg18) command=(foothold "$root/jg18" "$prior" "$root/jg17" --recheck); queue=jg18 ;;
        zy0[12]) command=(settle_probe "$root/$j"); queue=zy01 ;;
        zy0[34]) command=(settle_probe "$root/$j"); queue=zy03 ;;
        yk0[12]) command=(support_probe "$root/$j"); queue=yk01 ;;
        yk0[34]) command=(support_probe "$root/$j"); queue=yk03 ;;
        zl0[123]) command=(receive_pulse "$root/$j"); queue=zl01 ;;
        um07) command=(payload_fit "$root" 7); queue=um01 ;;
        um08) command=(payload_fit "$root" 8); queue=um01 ;;
        um15) command=(payload_fit "$root" 15); queue=um01 ;;
        um16) command=(payload_fit "$root" 16); queue=um01 ;;
        um0[1-6]|um09|um1[0-4]) command=(); queue=um01 ;;
        us0[1-4]) command=(repeat_public "$root/$j"); queue=us01 ;;
        ur01|ur03) command=(); queue=ur01 ;;
        ur02) command=(repeat_trials "$root" 1216201); queue=ur01 ;;
        ur04) command=(repeat_trials "$root" 1216202); queue=ur01 ;;
        ue0[24]) command=(edge_trials "$root/$j"); queue=ue02 ;;
        ug0[124]) command=(brake_wrench_trials "$root/$j"); queue=ug01 ;;
        uw0[1-4]) command=(brake_wrench_trials "$root/$j"); queue=uw01 ;;
        ub0[1-4]) command=(decel_balance "$root/$j"); queue=ub01 ;;
        zm01) command=(plate_probe "$root"); queue=$j ;;
        jg27) command=(rear_axis "$root/$j" "$prior"); queue=$j ;;
        jg26) command=(catch_balance "$root/$j" "$prior"); queue=$j ;;
        gh22) command=(handover_fused_measured "$root"); queue=$j ;;
        gh21) command=(handover_submit "$root"); queue=$j ;;
        jg25) command=(swing_axis "$root/$j" "$prior"); queue=$j ;;
        jg23|jg24) command=(brake_swap "$root/$j" "$prior"); queue=$j ;;
        jg22) command=(first_support_trials "$root/jg22" "$prior"); queue=jg22 ;;
        jg21) command=(front_lead "$root/jg21" "$prior" "$root/jg18"); queue=jg21 ;;
        gh17|gh18) command=(); queue=gh18 ;;
        gh20) command=(yaw_replay "$root"); queue=gh20 ;;
        gh19) command=(handover_prime "$root" --out "$root/handover/startup.json"); queue=gh18 ;;
        jg20) command=(load_projection "$root/jg20" "$prior" "$root/jg18"); queue=jg20 ;;
        xb01) command=(); queue=xb01 ;;
        xb02) command=(brake_first "$root" 1216201); queue=xb01 ;;
        jg19) command=(foothold "$root/jg19" "$prior" "$root/jg18" --pressure); queue=jg19 ;;
        xp01) command=(phase_intervention "$root/xp01" --xc); queue=xp01 ;;
        xp09|xp10) command=(receive_ramp "$root/$j"); queue=xp09 ;;
        xp08) command=(retry_guard "$root/$j"); queue=$j ;;
        xp11|xp12) command=(retry_release "$root/$j"); queue=xp11 ;;
        xp06) command=(pitch_training "$root/$j"); queue=$j ;;
        xp05) command=(pitch_relief "$root/$j"); queue=$j ;;
        zc0[1-8]) command=(stable_trials "$root/$j"); queue=zc01 ;;
        zs0[1234]) command=(stable_trials "$root/$j"); queue=zs01 ;;
        xp16) command=(initial_feet "$root/$j"); queue=$j ;;
        xp15|xp18|xp19|xp20) command=(switch_retry "$root/$j"); queue=$j ;;
        xp14) command=(switch_phases "$root/$j"); queue=$j ;;
        xp13) command=(lateral_ramp "$root/$j"); queue=$j ;;
        xp04) command=(swing_brake "$root/$j"); queue=$j ;;
        xp02|xp03|xp17) command=(boundary_intervention "$root/$j"); queue=$j ;;
        xc03) command=(); queue=xc03 ;;
        xc04) command=(crossed_pair "$root" 1216202); queue=xc03 ;;
        xf0[123]) command=(public_domains "$root/$j" "xd${j:2}" xc01 xc02 --training-support); queue=xf01 ;;
        zu01|zu05) command=(compare "$root/$j" --zero "$root/vc11"); queue=zu01 ;;
        zu0[234]) command=(public_domains "$root/$j" "xd0$(("${j: -1}"-1))" zt01 zt02 --training-support); queue=zu01 ;;
        zu0[678]) command=(public_domains "$root/$j" "xd0$(("${j: -1}"-5))" zt03 zt04 --training-support); queue=zu01 ;;
        zv01|zv05) command=(compare "$root/$j" --zero "$root/vc11"); queue=zv01 ;;
        zv0[234]) command=(public_domains "$root/$j" "xd0$(("${j: -1}"-1))" zq01 zq02 --training-support); queue=zv01 ;;
        zv0[678]) command=(public_domains "$root/$j" "xd0$(("${j: -1}"-5))" zq03 zq04 --training-support); queue=zv01 ;;
        zt01|zt03) command=(); queue=zt01 ;;
        zt02) command=(settle_refit "$root" 1216201); queue=zt01 ;;
        zt04) command=(settle_refit "$root" 1216202); queue=zt01 ;;
        zq01|zq03) command=(); queue=zq01 ;;
        zq02) command=(phase_pair "$root" 1216201); queue=zq01 ;;
        zq04) command=(phase_pair "$root" 1216202); queue=zq01 ;;
        xr01) command=(); queue=xr01 ;;
        xr02) command=(brake_refit "$root" 1216201); queue=xr01 ;;
        xv05) command=(compare "$root/xv05" --zero "$root/vc11"); queue=xv05 ;;
        xv0[678]) command=(public_domains "$root/$j" "xd0$(("${j: -1}"-5))" xr01 xr02 --training-support); queue=xv05 ;;
        xv01) command=(compare "$root/xv01" --zero "$root/vc11"); queue=xv01 ;;
        xv0[234]) command=(public_domains "$root/$j" "xd0$(("${j: -1}"-1))" xb01 xb02 --training-support); queue=xv01 ;;
        xe05) command=(compare "$root/xe05" --zero "$root/vc11"); queue=xe05 ;;
        xe0[678]) command=(public_domains "$root/$j" "xd0$(("${j: -1}"-5))" xc03 xc04 --training-support); queue=xe05 ;;
        xe01) command=(compare "$root/xe01" --zero "$root/vc11"); queue=xe01 ;;
        xe0[234]) command=(public_domains "$root/$j" "xd0$(("${j: -1}"-1))" xc01 xc02); queue=xe01 ;;
        *) exit 2 ;;
    esac
    folder="$root/$j"
    exec 8>"$folder/checks/collect.lock"
    flock -n 8 || exit 31
    echo "WAIT $j $(date -Is)"
    while :; do
        state=$(ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=10 -o 'ProxyCommand=python3 -m workbench.research.support.ssh_mss_proxy %h %p' "$host"           "cd $remote && if grep -q '^COLLECT $j ' logs/study-$queue.log; then echo ready; elif test -f logs/study-$queue.rc; then echo failed; elif tmux has-session -t go2-study-$queue; then echo running; else echo absent; fi") || state=unknown
        case "$state" in
            ready) break ;;
            failed|absent) echo "$j $state"; exit 32 ;;
            *) sleep 45 ;;
        esac
    done
    for attempt in 1 2 3; do
        if rsync -rt --checksum --timeout=90 "$host:$remote/$j/logs" "$host:$remote/$j/results" "$folder/"; then break; fi
        sleep 20
    done
    (cd "$folder"; sha256sum -c --quiet checks/inputs.sha256; sha256sum -c --quiet "logs/$j.outputs"; grep -q "^END $j 0 " logs/queue)
    echo "VERIFIED $j $(date -Is)"
    if [[ ${#command[@]} -eq 0 ]]; then continue; fi
    if [[ $j == xb02 ]]; then
        (cd "$root/xb01"; sha256sum -c --quiet logs/xb01.outputs)
    fi
    if [[ $j == xr02 ]]; then
        (cd "$root/xr01"; sha256sum -c --quiet logs/xr01.outputs)
    fi
    if [[ $j == xc04 ]]; then
        (cd "$root/xc03"; sha256sum -c --quiet logs/xc03.outputs)
    fi
    module=workbench.research.analysis.go2_robust_${command[0]}
    if (cd "$audit"; python3 -B -m "$module" "${command[@]:1}") >"$folder/checks/replay.log" 2>&1; then
        echo "REPLAYED $j $(date -Is)"
    else
        echo "REVIEW $j $(date -Is)"
        rc=1
    fi
done
exit "$rc"
