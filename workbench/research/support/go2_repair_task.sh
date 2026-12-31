#!/usr/bin/env bash
# Paired invhug14 simulation only. Run from this experiment's diagnostics root.
set -euo pipefail
label=$1
enabled=$2
[[ "$label" =~ ^task[a-zA-Z0-9_-]+$ && ("$enabled" == true || "$enabled" == false) ]]
install="$HOME/ws/newsim"
root="$PWD"
control=src/go2_repair_pivot_control.py
if [[ "$label" == taskLive ]]; then
    [[ "$enabled" == true ]]
    sha256sum --quiet -c pivot-live/study.sha256
    control=pivot-live/go2_repair_pivot_control.py
fi
[[ "$root" == "$install"/diagnostics/go2-repair-* ]]
exec 9>.control.lock
flock -n 9
result="$root/results/$label"
mkdir -m700 "$result"
mkdir "$result/out" "$result/d100-walk"
private=$(mktemp -d "$root/.task-$label.XXXXXXXX")
cp app/installed_{gui,ui}.py "$result/out/"
printf 'START %s %s task home=%s\n' "$label" "$(date -Is)" "$enabled" >> logs/queue
sid= pid= xid= slog= plog= watch=
auth="$private/display.auth"
finish(){
    local code=$?
    trap - EXIT
    set +e
    if [[ -n "$watch" ]]; then kill "$watch"; wait "$watch"; fi
    if [[ -n "$pid" ]]; then docker stop --timeout 20 "$pid"; fi
    if [[ -n "$sid" ]]; then docker stop --timeout 20 "$sid"; fi
    if [[ -n "$slog" ]]; then wait "$slog"; fi
    if [[ -n "$plog" ]]; then wait "$plog"; fi
    if [[ -n "$xid" ]]; then kill "$xid"; wait "$xid"; fi
    if [[ -f "$auth" ]]; then unlink "$auth"; fi
    if [[ -f "$private/gait.yaml" ]]; then unlink "$private/gait.yaml"; fi
    rmdir "$private"
    printf 'END %s %s %s\n' "$label" "$code" "$(date -Is)" >> "$root/logs/queue"
    exit "$code"
}
trap finish EXIT
gpu=GPU-bad354e5-f275-d990-caab-8aa0025827d1
[[ $(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader) == "$gpu" ]]
[[ -z $(nvidia-smi -i 1 --query-compute-apps=pid --format=csv,noheader) ]]
[[ -z $(docker ps -q --filter label=io.elesim.system_id=invhug14) ]]
[[ ! -S /tmp/.X11-unix/X89 && ! -e /tmp/.X89-lock ]]
export DISPLAY=:89
base="$install/diagnostics/inverse-ui-20261214-01"
prev="$install/diagnostics/flow-d100-20261214-09"
(cd "$prev"; sha256sum -c "$root/app/pilot39.sha256")
(cd "$base"; sha256sum -c "$root/app/mobile39.sha256")
sha256sum app/*.py checks/runtime_d100.py "$control" d100/pivot_015_short.npz > "logs/$label.sha256"
cd "$install"
cfg="$install/instances/invhug14/endpoints/sim-readiness/config/config.yaml"
[[ $(sha256sum "$cfg" | cut -d' ' -f1) == fd450783ab4b377fab02952913f5234407f291deb3489127a0d88beb3d64573c ]]
# Keep the installation and security material read-only. Pin the on/off copies
# to the exact two recorded config hashes without collecting private settings.
python3 - "$cfg" "$private/gait.yaml" "$enabled" <<'PY'
import hashlib, pathlib, sys
source,target,flag=sys.argv[1:]
raw=pathlib.Path(source).read_bytes()
assert raw.count(b'home_gait_enabled: false')==1
if flag=='true':
    raw=raw.replace(b'home_gait_enabled: false',b'home_gait_enabled: true')
    assert hashlib.sha256(raw).hexdigest()=='c8f4e94c3de456d17575b8ae010d985cb19c429b103a05772fa476cf3b42b565'
print('TASK_CONFIG',hashlib.sha256(raw).hexdigest())
with pathlib.Path(target).open('xb') as f:
    f.write(raw)
PY
chmod 600 "$private/gait.yaml"
stack=(bin/elesim-compose -f containers/compose.yaml -f containers/compose.instances.yaml)
mapfile -t roles < <("${stack[@]}" config --services | grep '^svc-invhug14-')
[[ ${#roles[@]} -eq 3 ]]
role(){
    printf '%s\n' "${roles[@]}" | grep "^svc-invhug14-$1-readiness-"
}
sim=$(role sim)
pilot=$(role pilot)
ui=$(role ui)
printf 'services:\n' > "$result/placement.yaml"
for svc in "$sim" "$pilot"; do
    cat >> "$result/placement.yaml" <<YAML
  $svc:
    deploy:
      resources:
        reservations:
          devices: !override
            - driver: nvidia
              device_ids: ["$gpu"]
              capabilities: [gpu]
YAML
done
stack+=(-f "$result/placement.yaml")
"${stack[@]}" config --format json | python3 -c '
import sys,json
services=json.load(sys.stdin)["services"]
gpu,sim,pilot,ui=sys.argv[1:]
for role,pin in ((sim,"ded33b0663dff0a62e1779a21c3e0a5b75f0b7ab7b04c5b3e07463ecc66ed25d"),
                 (pilot,"8878cc025dc6526dd4feb71ea8f45bc5e5af2150c095b274242e62c454090420"),
                 (ui,"dd07711828271fd2482c5694b87415e25c5ca0a67955e667976bc87ca9744d03")):
    s=services[role]
    assert s["image"]=="sha256:"+pin
    devices=s.get("deploy",{}).get("resources",{}).get("reservations",{}).get("devices",[])
    assert [d["device_ids"] for d in devices]==([] if role==ui else [[gpu]])
    print("PIN",role,s["image"],devices)' "$gpu" "$sim" "$pilot" "$ui"
touch "$auth"
chmod 600 "$auth"
xauth -f "$auth" add :89 . "$(mcookie)"
Xvfb :89 -auth "$auth" -nolisten tcp -screen 0 1600x1200x24 >"$result/display.log" 2>&1 &
xid=$!
sleep 1
XAUTHORITY="$auth" xdpyinfo >/dev/null
nvidia-smi -i 1 --query-gpu=timestamp,memory.used,utilization.gpu --format=csv -l 5 >"$result/gpu.csv" &
watch=$!
site=/usr/local/lib/python3.10/dist-packages
args=()
while read -r _ file; do args+=(-v "$base/$file:$site/elesim_pilot/$file:ro"); done < "$root/app/mobile39.sha256"
while read -r _ file; do args+=(-v "$prev/$file:$site/elesim_pilot/${file#pilot/}:ro"); done < "$root/app/pilot39.sha256"
args+=(-v "$base/hug-d100:/opt/elesim/data/policies/hug-d100:ro")
sargs=(-v "$private/gait.yaml:/opt/elesim/config/config.yaml:ro"
       -v "$result/d100-walk:/tmp/d100-walk:rw"
       -v "$root/checks/runtime_d100.py:$site/elesim_sim/runtime.py:ro"
       -v "$root/app/go2_repair_pivot_overlay.py:$site/go2_repair_pivot_overlay.py:ro"
       -v "${root}/${control}:$site/go2_repair_pivot_control.py:ro"
       -v "$root/d100/pivot_015_short.npz:/trial/d100/pivot_015_short.npz:ro")
run=("${stack[@]}" run --rm --no-deps --pull never)
sid=$("${run[@]}" -d "${sargs[@]}" "$sim")
[[ "$sid" =~ ^[a-f0-9]{64}$ ]]
echo "$sid" > "$result/sim.id"
docker logs --timestamps -f "$sid" >"$result/sim.log" 2>&1 &
slog=$!
pid=$("${run[@]}" -d "${args[@]}" "$pilot")
[[ "$pid" =~ ^[a-f0-9]{64}$ ]]
echo "$pid" > "$result/pilot.id"
docker logs --timestamps -f "$pid" >"$result/pilot.log" 2>&1 &
plog=$!
for id in "$sid" "$pid"; do
    [[ $(docker exec "$id" nvidia-smi --query-gpu=uuid --format=csv,noheader) == "$gpu" ]]
done
for i in {1..240}; do
    [[ $(docker inspect -f '{{.State.Running}}' "$sid" "$pid") == $'true\ntrue' ]]
    if grep -Fq 'cuRobo planner ready' "$result/pilot.log"; then break; fi
    sleep 2
done
grep -Fq 'cuRobo planner ready' "$result/pilot.log"
"${run[@]}" -T --entrypoint /bin/bash -e DISPLAY=:89 -e XAUTHORITY=/run/test-display \
    -e LP_NUM_THREADS=3 -e LIBGL_ALWAYS_SOFTWARE=1 -v "$auth:/run/test-display:ro" \
    -v "$result/out:/evidence" "$ui" -c '
set -e
source /opt/ros/humble/setup.bash
source /opt/elesim/ros/install/setup.bash
export PYTHONPATH=/evidence:$PYTHONPATH
exec python3 /evidence/installed_ui.py --output /evidence/task --evaluation-mode installed \
    --reset-sim --gui --video --require-see --require-adapointr --position .92 0 .55 \
    --timeout 1200 --home-timeout 120'
