#!/bin/bash
# Run on the simulation host inside one new, private installation diagnostics root.
set -euo pipefail
label=$1
shift
[[ $label =~ ^[a-zA-Z0-9_-]+$ && $PWD == "$HOME"/ws/newsim/diagnostics/go2-repair-* ]]
[[ $1 =~ ^go2_[a-z0-9_]+\.py$ ]]
install="$HOME/ws/newsim"
stack=("$install/bin/elesim-compose" -f "$install/containers/compose.instances.yaml")
service=$("${stack[@]}" config --services | grep '^svc-test-sim-readiness-')
[[ "$service" != *$'\n'* && -n "$service" ]]
gpu=GPU-bad354e5-f275-d990-caab-8aa0025827d1
image=sha256:ded33b0663dff0a62e1779a21c3e0a5b75f0b7ab7b04c5b3e07463ecc66ed25d
[[ $(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader) == "$gpu" ]]
# Reproduce the registered study even when the installation has moved on.
config_args=()
if [[ -f study-config.yaml ]]; then
    echo 'c8f4e94c3de456d17575b8ae010d985cb19c429b103a05772fa476cf3b42b565  study-config.yaml' | sha256sum --check --status
    config_args=(-v "$PWD/study-config.yaml:/opt/elesim/config/config.yaml:ro")
fi
mkdir -p logs results
printf 'START %s %s %q ' "$label" "$(date -Is)" "$1" >> logs/queue
printf '%q ' "${@:2}" >> logs/queue
printf '\n' >> logs/queue
trap 'printf "END %s %s %s\n" "$label" "$?" "$(date -Is)" >> logs/queue' EXIT
exec 9>.control.lock
flock -n 9 || exit 31
cat > gpu1.yaml <<YAML
services:
  $service:
    image: "$image"
    deploy:
      resources:
        reservations:
          devices: !override
            - driver: nvidia
              device_ids: ["$gpu"]
              capabilities: [gpu]
    network_mode: !override "none"
    networks: !reset []
YAML
stack+=(-f "$PWD/gpu1.yaml")
"${stack[@]}" config --format json | python3 -c '
import json,sys
service,image,gpu=sys.argv[1:]
s=json.load(sys.stdin)["services"][service]
assert s["image"]==image,(s["image"],image)
assert s["network_mode"]=="none"
assert [d["device_ids"] for d in s["deploy"]["resources"]["reservations"]["devices"]]==[[gpu]]
print("PIN",service,image,gpu)' "$service" "$image" "$gpu"
sha256sum src/*.py src/home_gait/* plans/*.json d100/*.npz > "logs/$label.sha256"
worker=$1
shift
"${stack[@]}" run --rm -T --no-deps --pull never "${config_args[@]}" -v "$PWD:/trial:ro" -v "$PWD/results:/out" --entrypoint /bin/bash "$service" -c '
set -e
ulimit -c 0
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONDONTWRITEBYTECODE=1
# The installed service runs as a numeric UID without a passwd entry.
export TORCHINDUCTOR_CACHE_DIR=/tmp/torch_go2
nvidia-smi --query-gpu=uuid,name --format=csv
test "$(nvidia-smi --query-gpu=uuid --format=csv,noheader)" = "$1" || exit 37
shift
source /opt/ros/humble/setup.bash
source /opt/elesim/ros/install/setup.bash
cd /out
export PYTHONPATH=/trial/src:${PYTHONPATH:-}
exec python3 -u "$@"' bash "$gpu" "/trial/src/$worker" "$@"
