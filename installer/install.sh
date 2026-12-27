#!/usr/bin/env bash

set -euo pipefail

repository="${ELESIM_REPOSITORY:-jpyaaa3/elesim}"
ref="${ELESIM_REF:-main}"
invocation_dir="${ELESIM_INVOCATION_DIR:-$PWD}"
gui_port="${ELESIM_GUI_PORT:-8765}"
raw_url="${ELESIM_BOOTSTRAP_URL:-https://raw.githubusercontent.com/${repository}/${ref}/installer/bootstrap.py}"
cache_dir="${ELESIM_CACHE_DIR:-$HOME/.cache/elesim/setup}"
source_revision_file=""
bootstrap_file="$cache_dir/bootstrap.py"
bootstrap_tmp=""
bootstrap_publish_tmp=""
archive_env_file=""
bootstrap_docker_config_dir=""
browser_pid=""
gui_release_handoff=""

fail() {
  printf 'EleSim bootstrap error: %s\n' "$*" >&2
  exit 2
}

has_terminal() {
  # /dev/tty can exist and be readable without a controlling terminal.
  ( : </dev/tty ) 2>/dev/null
}

cleanup() {
  if [[ -n "$gui_release_handoff" ]]; then
    rm -f -- "$gui_release_handoff"
  fi
  if [[ -n "$bootstrap_tmp" ]]; then
    rm -f -- "$bootstrap_tmp" >/dev/null 2>&1 || true
  fi
  if [[ -n "$bootstrap_publish_tmp" ]]; then
    rm -f -- "$bootstrap_publish_tmp" >/dev/null 2>&1 || true
  fi
  if [[ -n "$archive_env_file" ]]; then
    rm -f -- "$archive_env_file" >/dev/null 2>&1 || true
  fi
  if [[ -n "$bootstrap_docker_config_dir" ]]; then
    rm -f -- "$bootstrap_docker_config_dir/config.json" >/dev/null 2>&1 || true
    rmdir -- "$bootstrap_docker_config_dir" >/dev/null 2>&1 || true
  fi
  if [[ -n "$browser_pid" ]]; then
    kill "$browser_pid" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT INT TERM

command -v curl >/dev/null 2>&1 || fail "Curl is required"
[[ "$gui_port" =~ ^[0-9]+$ ]] && ((gui_port >= 1 && gui_port <= 65535)) || \
  fail "ELESIM_GUI_PORT must be in 1..65535"
[[ -d "$invocation_dir" ]] || fail "Invocation directory does not exist: $invocation_dir"

# A scoped update needs the revision authenticated by bootstrap after the
# short-lived setup process exits.  Derive this path from the invocation
# directory and command, never from an ambient caller-provided path.  The
# outer update wrapper removes the previous handoff too; this second removal
# keeps direct `install.sh ... update` invocations fail-closed as well.
for argument in "$@"; do
  if [[ "$argument" == "update" && "${ELESIM_SCOPED_UPDATE:-0}" == "1" ]]; then
    source_revision_file="$invocation_dir/maintenance/.bootstrap-source-revision"
    rm -f -- "$source_revision_file"
    break
  fi
done

docker_cmd=(docker)
if ! command -v docker >/dev/null 2>&1; then
  if [[ ! -r /etc/os-release ]] || ! grep -q '^ID=ubuntu$' /etc/os-release; then
    fail "Docker is missing. Install Docker Engine and the Compose plugin first."
  fi
  answer="n"
  if has_terminal; then
    read -r -p "Docker is missing. Do you want to install Docker? [y/N]: " answer </dev/tty
  fi
  if [[ "$answer" =~ ^[Yy]$ ]]; then
    sudo apt-get update
    sudo apt-get install -y docker.io
    if ! sudo apt-get install -y docker-compose-v2; then
      sudo apt-get install -y docker-compose-plugin
    fi
    sudo systemctl enable --now docker
  else
    fail "Docker is missing. Install Docker Engine and the Compose plugin first."
  fi
fi

if [[ -n ${DOCKER_HOST:-} ]]; then
  fail "DOCKER_HOST overrides are not supported because an EleSim install pins a local Docker context and exact daemon. Unset DOCKER_HOST and rerun setup."
fi

# Bound host probes only. Pulls, the setup GUI and image builds must be
# allowed to run past these deadlines.
docker_probe=()
sudo_probe=()
gpu_timeout=()
if command -v timeout >/dev/null 2>&1; then
  docker_probe=(timeout -k 2 15)
  # Keep sudo in the terminal's foreground while the operator authenticates.
  sudo_probe=(timeout --foreground -k 2 60)
  gpu_timeout=(timeout -k 2 5)
fi
elesim_query_docker() {
  local result status attempt
  for attempt in 1 2; do
    if result="$("${docker_probe[@]}" "${docker_cmd[@]}" "$@" 2>/dev/null)"; then
      printf '%s\n' "$result"
      return 0
    else
      status=$?
    fi
    if (( attempt == 2 || (status != 124 && status != 137) )); then
      return "$status"
    fi
    printf '[bootstrap] Docker %s query timed out, retrying once.\n' "$1" >&2
  done
}

# Capture one daemon snapshot. A timeout must never trigger a sudo prompt.
info_status=0
info_format='{{.Name}}|{{.ID}}|{{.MemTotal}}'
docker_facts="$(elesim_query_docker info --format "$info_format")" || info_status=$?
if (( info_status == 124 || info_status == 137 )); then
  fail "Docker Engine did not respond after two attempts. Check the selected engine and retry."
elif (( info_status != 0 )); then
  if docker_facts="$("${sudo_probe[@]}" sudo docker info --format "$info_format" 2>/dev/null)"; then
    docker_cmd=(sudo docker)
    printf '%s\n' "[bootstrap] The current shell lacks Docker permissions; sudo will be used for this run only."
    printf '%s\n' "[bootstrap] Run sudo usermod -aG docker \"$USER\" and log in again to use the generated commands without sudo."
  else
    fail "Docker daemon is not running or is not reachable"
  fi
fi

elesim_query_docker compose version >/dev/null || \
  fail "Docker Compose v2 plugin ('docker compose') is required"

# Docker Desktop and a native Engine use the same CLI. Record the selected
# backend without changing the user's context; setup pins that daemon and
# generates the matching direct-host or Tailscale-sidecar runtime.
IFS='|' read -r docker_backend_name docker_engine_id docker_memory_bytes <<< "$docker_facts"
docker_context_name="$(elesim_query_docker context show)" || docker_context_name=""
docker_context_endpoint="$(elesim_query_docker context inspect "$docker_context_name" --format '{{(index .Endpoints "docker").Host}}')" || docker_context_endpoint=""
docker_host_override="${DOCKER_HOST:-}"
case "$docker_context_endpoint" in
  unix://*|npipe://*) ;;
  ssh://*|tcp://*)
    fail "remote Docker contexts are not supported because EleSim mounts local absolute installation paths: context=${docker_context_name} endpoint=${docker_context_endpoint}"
    ;;
  *)
    fail "Docker context endpoint is missing or unsupported: context=${docker_context_name:-unknown} endpoint=${docker_context_endpoint:-unknown}"
    ;;
esac
docker_backend_kind="native"
if [[ "$docker_backend_name" == "docker-desktop" || "$docker_context_name" == "desktop-linux" ]]; then
  docker_backend_kind="docker-desktop"
fi
tailscale_interfaces=""
if command -v ip >/dev/null 2>&1; then
  tailscale_interfaces="$(ip -o link show 2>/dev/null | awk -F': ' '$2 ~ /^tailscale[0-9]+$/ {printf "%s%s", separator, $2; separator=","}' || true)"
fi
printf '%s\n' "[bootstrap] Docker backend=${docker_backend_kind}"
printf '%s\n' "[bootstrap] name=${docker_backend_name:-unknown}"
printf '%s\n' "[bootstrap] context=${docker_context_name:-unknown}"
printf '%s\n' "[bootstrap] endpoint=${docker_context_endpoint}"
printf '%s\n' "[bootstrap] engine=${docker_engine_id:-unknown}"
if [[ -n "$tailscale_interfaces" ]]; then
  printf '%s\n' "[bootstrap] host tailscale interfaces=${tailscale_interfaces}"
else
  printf '%s\n' "[bootstrap] host tailscale interfaces=none"
fi

mkdir -p "$cache_dir" "$HOME/.local/share/elesim" "$HOME/.local/bin"
bootstrap_tmp="$(mktemp "$cache_dir/.bootstrap.py.XXXXXX")"
for attempt in 1 2 3 4; do
  if status="$(curl -fsSL "$raw_url" -o "$bootstrap_tmp" -w '%{http_code}')"; then
    break
  else
    result=$?
  fi
  retry=1
  case "$result:$status" in
    5:*|6:*|7:*|18:*|28:*|52:*|55:*|56:*|22:408|22:429|22:500|22:502|22:503|22:504) ;;
    *) retry=0 ;;
  esac
  if (( ! retry || attempt == 4 )); then
    detail="[bootstrap] host=$(hostname) role=setup stage=bootstrap-download curl_exit=$result HTTP=$status attempt=$attempt/4 retries stopped"
    detail+=". Check the source URL, DNS and HTTPS access before rerunning installation."
    if failure_log="$(mktemp "$cache_dir/bootstrap-download.XXXXXX.log")" && printf '%s\n' "$detail" > "$failure_log"; then
      echo "$detail log=$failure_log" >&2
    else
      echo "$detail log unavailable. Check setup cache permissions." >&2
    fi
    exit "$result"
  fi
  delay=$((2 ** attempt))
  echo "[bootstrap] curl $result HTTP $status (attempt $attempt/4). Retrying in ${delay}s" >&2
  sleep "$delay"
done
# Publish a cache copy atomically, but execute only this invocation's unique
# download.  A concurrent install may replace the shared cache after this
# point without changing the bootstrap bytes mounted/executed below.
bootstrap_publish_tmp="$(mktemp "$cache_dir/.bootstrap-publish.XXXXXX")"
cp -- "$bootstrap_tmp" "$bootstrap_publish_tmp"
mv -f -- "$bootstrap_publish_tmp" "$bootstrap_file"
bootstrap_publish_tmp=""
if [[ -n "${ELESIM_ARCHIVE_URL:-}" ]]; then
  case "$ELESIM_ARCHIVE_URL" in
    *$'\n'*|*$'\r'*) fail "ELESIM_ARCHIVE_URL must not contain newlines" ;;
  esac
  archive_env_file="$(mktemp "$cache_dir/.archive-env.XXXXXX")"
  printf 'ELESIM_ARCHIVE_URL=%s\n' "$ELESIM_ARCHIVE_URL" >"$archive_env_file"
fi

host_arch="$(uname -m)"
host_os_id=""
host_os_version=""
if [[ -r /etc/os-release ]]; then
  host_os_id="$(sed -n 's/^ID=//p' /etc/os-release | head -n 1 | tr -d '"')"
  host_os_version="$(sed -n 's/^VERSION_ID=//p' /etc/os-release | head -n 1 | tr -d '"')"
fi
host_jetson=0
host_l4t_release=""
if [[ -r /etc/nv_tegra_release ]]; then
  host_l4t_release="$(head -n 1 /etc/nv_tegra_release)"
fi
if [[ -r /etc/nv_tegra_release ]] || \
   { [[ -r /proc/device-tree/model ]] && grep -qi jetson /proc/device-tree/model; }; then
  host_jetson=1
fi
host_wsl=0
if [[ -n "${WSL_DISTRO_NAME:-}" ]] || \
   { [[ -r /proc/sys/kernel/osrelease ]] && grep -qi microsoft /proc/sys/kernel/osrelease; }; then
  host_wsl=1
fi
host_wslg=0
# Docker bind mounts can leave an empty /mnt/wslg on native Linux.
if [[ "$host_wsl" == 1 && -d /mnt/wslg ]]; then
  host_wslg=1
fi
host_display=0
if [[ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]]; then
  host_display=1
fi
host_gpu_list=""
gpu_probe="$(command -v nvidia-smi || true)"
if [[ -z "$gpu_probe" && -x /usr/lib/wsl/lib/nvidia-smi ]]; then
  gpu_probe=/usr/lib/wsl/lib/nvidia-smi
fi
if [[ -n "$gpu_probe" ]]; then
  # Runtime placement needs the inventory. The release recipe owns CUDA targets.
  host_gpu_list="$("${gpu_timeout[@]}" "$gpu_probe" -L 2>/dev/null)" || host_gpu_list=""
fi
# Native Robot setup needs the host ROS toolchain.  The generic bootstrap
# container is intentionally a small Python image and cannot see host
# `/opt/ros`, `/usr/bin/colcon`, or the host build toolchain.  On a Jetson with
# the supported ROS 2 Humble prerequisites, run the bootstrap itself in an
# isolated host venv instead.  This keeps Python packages in the EleSim cache
# while allowing the native installer to build the ROSIDL overlay in the
# selected prefix.  Other hosts and incomplete Jetson hosts retain the
# container bootstrap path.
host_bootstrap=0
host_python="$(command -v python3 2>/dev/null || true)"
if ((host_jetson)) &&
   [[ -n "$host_python" ]] &&
   [[ -r /opt/ros/humble/setup.bash ]] &&
   command -v colcon >/dev/null 2>&1 &&
   "$host_python" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)' >/dev/null 2>&1 &&
   "$host_python" -m venv --help >/dev/null 2>&1; then
  host_bootstrap=1
fi
gui_token="$(od -An -N24 -tx1 /dev/urandom | tr -d ' \n')"
gui_mode=1
for argument in "$@"; do
  case "$argument" in
    wizard|install|update|status)
      gui_mode=0
      break
      ;;
    gui)
      gui_mode=1
      break
      ;;
  esac
done

port_is_in_use() {
  (exec 3<>"/dev/tcp/127.0.0.1/$1") >/dev/null 2>&1
}

if ((gui_mode)); then
  requested_gui_port="$gui_port"
  attempts=0
  while port_is_in_use "$gui_port"; do
    ((attempts += 1))
    if ((attempts >= 100 || gui_port >= 65535)); then
      fail "could not find an available GUI port near ${requested_gui_port}"
    fi
    ((gui_port += 1))
  done
  if [[ "$gui_port" != "$requested_gui_port" ]]; then
    printf '%s\n' \
      "[bootstrap] GUI port ${requested_gui_port} is in use; selected another available port: ${gui_port}"
  fi
fi
no_open="${ELESIM_NO_OPEN:-0}"
unitree_ros2_ws="${ELESIM_UNITREE_ROS2_WS:-${UNITREE_ROS2_WS:-$HOME/ros2_ws}}"
host_user="${ELESIM_HOST_USER:-${USER:-${LOGNAME:-dev}}}"
# The setup image intentionally does not mount the host passwd database.  A
# few Python build tools still call getpass.getuser(), which only consults the
# conventional environment variables before falling back to that database.
# Pass one deterministic, shell-safe account label through every bootstrap
# path so a missing passwd entry cannot abort Developer setup with
# ``No username found``.
if [[ ! "$host_user" =~ ^[a-z_][a-z0-9_-]{0,31}$ ]]; then
  host_user=dev
fi
for argument in "$@"; do
  if [[ "$argument" == "--no-open" ]]; then
    no_open=1
  fi
done

if ((gui_mode)); then
  gui_release_handoff="$(mktemp "$cache_dir/.gui-release.XXXXXX")"
fi

docker_args=(
  run --rm -i
  --user "$(id -u):$(id -g)"
  --workdir "$invocation_dir"
  --env "HOME=$HOME"
  --env "USER=$host_user"
  --env "LOGNAME=$host_user"
  --env "USERNAME=$host_user"
  --env "ELESIM_OPERATOR_HOME=$HOME"
  --env "ELESIM_REPOSITORY=$repository"
  --env "ELESIM_REF=$ref"
  --env "ELESIM_CACHE_DIR=$cache_dir"
  --env "ELESIM_VERBOSE=${ELESIM_VERBOSE:-0}"
  --env "ELESIM_BUILD_PROGRESS=${ELESIM_BUILD_PROGRESS:-compact}"
  --env "ELESIM_INVOCATION_DIR=$invocation_dir"
  --env "ELESIM_GUI_HOST=0.0.0.0"
  --env "ELESIM_GUI_PORT=$gui_port"
  --env "ELESIM_GUI_TOKEN=$gui_token"
  --env "ELESIM_GUI_RELEASE_HANDOFF=$gui_release_handoff"
  --env "ELESIM_VERIFY_BOOTSTRAP_SOURCE=1"
  --env "ELESIM_HOST_ARCH=$host_arch"
  --env "ELESIM_HOST_OS_ID=$host_os_id"
  --env "ELESIM_HOST_OS_VERSION=$host_os_version"
  --env "ELESIM_HOST_JETSON=$host_jetson"
  --env "ELESIM_HOST_L4T_RELEASE=$host_l4t_release"
  --env "ELESIM_HOST_WSL=$host_wsl"
  --env "ELESIM_HOST_WSLG=$host_wslg"
  --env "ELESIM_HOST_DISPLAY=$host_display"
  --env "ELESIM_HOST_TAILSCALE_INTERFACES=$tailscale_interfaces"
  --env "ELESIM_HOST_USER=$host_user"
  --env "ELESIM_HOST_GPU_LIST=$host_gpu_list"
  --env "ELESIM_HOST_DOCKER_MEMORY_BYTES=$docker_memory_bytes"
  --env "ELESIM_HOST_DOCKER_BACKEND=$docker_backend_kind"
  --env "ELESIM_HOST_DOCKER_CONTEXT=$docker_context_name"
  --env "ELESIM_HOST_DOCKER_ENGINE_ID=$docker_engine_id"
  --env "ELESIM_HOST_DOCKER_ENDPOINT=$docker_context_endpoint"
  --env "ELESIM_HOST_DOCKER_HOST_OVERRIDE=$docker_host_override"
  --volume "$HOME:$HOME"
  --volume "$bootstrap_tmp:/tmp/elesim-bootstrap.py:ro"
)
# Unset options must not overwrite the installed hardware or private network.
robot_options=(
  ELESIM_UNITREE_INTERFACE ELESIM_UNITREE_DOMAIN_ID ELESIM_UNITREE_ROS2_WS UNITREE_ROS2_WS
  ELESIM_ROBOT_PROFILE ELESIM_ROBOT_DEVICE ELESIM_ROBOT_IMU_DEVICE ELESIM_ROBOT_BAUDRATE ELESIM_ROBOT_CLAW
)
for key in "${robot_options[@]}"; do
  if [[ -v "$key" ]]; then
    docker_args+=(--env "$key=${!key}")
  fi
done
if [[ -n "$source_revision_file" ]]; then
  docker_args+=(--env "ELESIM_SOURCE_REVISION_FILE=$source_revision_file")
fi
if [[ -n "$archive_env_file" ]]; then
  docker_args+=(--env-file "$archive_env_file")
fi
if ((gui_mode)); then
  docker_args+=(--volume "$gui_release_handoff:$gui_release_handoff")
  docker_args+=(--publish "127.0.0.1:${gui_port}:${gui_port}")
elif has_terminal; then
  docker_args+=(--tty)
fi
case "$invocation_dir/" in
  "$HOME/"*) ;;
  *) docker_args+=(--volume "$invocation_dir:$invocation_dir") ;;
esac
case "$unitree_ros2_ws/" in
  "$HOME/"*|"$invocation_dir/"*) ;;
  *)
    if [[ "$unitree_ros2_ws" == /* && -d "$unitree_ros2_ws" ]]; then
      docker_args+=(--volume "$unitree_ros2_ws:$unitree_ros2_ws:ro")
    fi
    ;;
esac
if [[ -n "${SSH_AUTH_SOCK:-}" && -S "${SSH_AUTH_SOCK}" ]]; then
  docker_args+=(
    --env "SSH_AUTH_SOCK=$SSH_AUTH_SOCK"
    --volume "$SSH_AUTH_SOCK:$SSH_AUTH_SOCK"
  )
fi

# The bootstrap image is public and is pulled by the host Docker CLI.  A WSL
# Docker CLI may inherit a Windows credential helper such as
# `docker-credential-desktop.exe` from ~/.docker/config.json; Linux then tries
# to execute that PE binary and fails with `Exec format error` before the
# Python bootstrap can even start.  Pull this one public image through an
# isolated, empty Docker config instead of mutating or deleting the user's
# credentials.  The config is passed as a Docker CLI global option, so it also
# covers the temporary `sudo docker` fallback.
bootstrap_docker_cmd=("${docker_cmd[@]}")
if (( !host_bootstrap )); then
  bootstrap_docker_config_dir="$(mktemp -d "$cache_dir/.docker-config.XXXXXX")"
  printf '%s\n' '{}' >"$bootstrap_docker_config_dir/config.json"
  chmod 700 "$bootstrap_docker_config_dir"
  chmod 600 "$bootstrap_docker_config_dir/config.json"
  bootstrap_docker_cmd+=(--config "$bootstrap_docker_config_dir")
fi

host_bootstrap_env=(
  "ELESIM_GUI_RELEASE_HANDOFF=$gui_release_handoff"
  "HOME=$HOME"
  "USER=$host_user"
  "LOGNAME=$host_user"
  "USERNAME=$host_user"
  "ELESIM_OPERATOR_HOME=$HOME"
  "ELESIM_REPOSITORY=$repository"
  "ELESIM_REF=$ref"
  "ELESIM_CACHE_DIR=$cache_dir"
  "COLCON_HOME=$cache_dir/colcon"
  "ROS_HOME=$cache_dir/ros"
  "PYTHONNOUSERSITE=1"
  # The operation-lock wrapper uses its installed maintenance package only
  # to acquire the lock. Do not let that old package shadow the new setup.
  "PYTHONPATH="
  "PYTHONHOME="
  "ELESIM_INVOCATION_DIR=$invocation_dir"
  "ELESIM_GUI_HOST=127.0.0.1"
  "ELESIM_GUI_PORT=$gui_port"
  "ELESIM_GUI_TOKEN=$gui_token"
  "ELESIM_VERIFY_BOOTSTRAP_SOURCE=1"
  "ELESIM_HOST_ARCH=$host_arch"
  "ELESIM_HOST_OS_ID=$host_os_id"
  "ELESIM_HOST_OS_VERSION=$host_os_version"
  "ELESIM_HOST_JETSON=$host_jetson"
  "ELESIM_HOST_L4T_RELEASE=$host_l4t_release"
  "ELESIM_HOST_WSL=$host_wsl"
  "ELESIM_HOST_WSLG=$host_wslg"
  "ELESIM_HOST_DISPLAY=$host_display"
  "ELESIM_HOST_TAILSCALE_INTERFACES=$tailscale_interfaces"
  "ELESIM_HOST_USER=$host_user"
  "ELESIM_HOST_GPU_LIST=$host_gpu_list"
  "ELESIM_HOST_DOCKER_MEMORY_BYTES=$docker_memory_bytes"
  "ELESIM_HOST_DOCKER_BACKEND=$docker_backend_kind"
  "ELESIM_HOST_DOCKER_CONTEXT=$docker_context_name"
  "ELESIM_HOST_DOCKER_ENGINE_ID=$docker_engine_id"
  "ELESIM_HOST_DOCKER_ENDPOINT=$docker_context_endpoint"
  "ELESIM_HOST_DOCKER_HOST_OVERRIDE=$docker_host_override"
)
for key in "${robot_options[@]}"; do
  if [[ -v "$key" ]]; then
    host_bootstrap_env+=("$key=${!key}")
  fi
done
if [[ -n "${ELESIM_ARCHIVE_URL:-}" ]]; then
  # Keep a custom archive URL in the environment rather than exposing it in
  # the host bootstrap command line.  The container path uses the same
  # env-file mechanism above.
  host_bootstrap_env+=("ELESIM_ARCHIVE_URL=$ELESIM_ARCHIVE_URL")
fi
if [[ -n "$source_revision_file" ]]; then
  host_bootstrap_env+=("ELESIM_SOURCE_REVISION_FILE=$source_revision_file")
fi

gui_url="http://127.0.0.1:${gui_port}/?token=${gui_token}"
if ((gui_mode)); then
  printf '%s\n' "[bootstrap] ${gui_url}"
  printf '%s\n' "[remote] ssh -L ${gui_port}:127.0.0.1:${gui_port} -p <ssh-port> <user>@<server>"
fi
if ((gui_mode)) && [[ "$no_open" != "1" ]] && \
   command -v xdg-open >/dev/null 2>&1 && \
   [[ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]]; then
  (
    for _attempt in $(seq 1 180); do
      if curl -fsS "http://127.0.0.1:${gui_port}/" >/dev/null 2>&1; then
        xdg-open "$gui_url" >/dev/null 2>&1 || true
        exit 0
      fi
      sleep 1
    done
  ) &
  browser_pid="$!"
fi

if ((gui_mode)); then
  gui_arguments=(gui)
  for argument in "$@"; do
    if [[ "$argument" != "gui" ]]; then
      gui_arguments+=("$argument")
    fi
  done
  if ((host_bootstrap)); then
    env "${host_bootstrap_env[@]}" "$host_python" "$bootstrap_tmp" \
      "${gui_arguments[@]}" \
      --host 127.0.0.1 \
      --port "$gui_port" \
      --token "$gui_token" \
      --invocation-dir "$invocation_dir" \
      --repo "$repository" \
      --ref "$ref"
  else
    "${bootstrap_docker_cmd[@]}" "${docker_args[@]}" python:3.10-slim \
      python /tmp/elesim-bootstrap.py \
        "${gui_arguments[@]}" \
        --host 0.0.0.0 \
        --port "$gui_port" \
        --token "$gui_token" \
        --invocation-dir "$invocation_dir" \
        --repo "$repository" \
        --ref "$ref"
  fi
  if [[ -s "$gui_release_handoff" ]]; then
    mapfile -t post_install_commands < "$gui_release_handoff"
    (( ${#post_install_commands[@]} >= 1 && ${#post_install_commands[@]} <= 2 )) || \
      fail "Invalid post-install command handoff"
    release_command="${post_install_commands[0]}"
    [[ "$release_command" == /*/elesim-release && -x "$release_command" ]] || fail "Invalid release command handoff"
    developer_command=""
    if (( ${#post_install_commands[@]} == 2 )); then
      developer_command="${post_install_commands[1]}"
      release_bin_dir="${release_command%/*}"
      [[ "$developer_command" == "$release_bin_dir/elesim-dev" && -x "$developer_command" ]] || \
        fail "Invalid developer command handoff"
    fi
    printf '%s\n' '[bootstrap] Building and publishing the first runtime release.'
    "$release_command"
    if [[ -n "$developer_command" ]]; then
      printf '%s\n' '[bootstrap] Starting the persistent development container.'
      if has_terminal; then
        "$developer_command" </dev/tty
      else
        # Non-interactive bootstrap still builds and starts the persistent
        # service, but cannot keep an attached shell open.
        "$developer_command" true
        printf '%s\n' '[bootstrap] Run elesim-dev from the installation bin to open its shell.'
      fi
    fi
  fi
elif has_terminal; then
  if ((host_bootstrap)); then
    env "${host_bootstrap_env[@]}" "$host_python" "$bootstrap_tmp" "$@" </dev/tty
  else
    "${bootstrap_docker_cmd[@]}" "${docker_args[@]}" python:3.10-slim \
      python /tmp/elesim-bootstrap.py "$@" </dev/tty
  fi
else
  if ((host_bootstrap)); then
    env "${host_bootstrap_env[@]}" "$host_python" "$bootstrap_tmp" "$@"
  else
    "${bootstrap_docker_cmd[@]}" "${docker_args[@]}" python:3.10-slim \
      python /tmp/elesim-bootstrap.py "$@"
  fi
fi
