#!/usr/bin/env bash
set -euo pipefail
elesim_operation_lock=/home/hckang/ws/newsim/instances/.locks/install.lock
elesim_operation_maintenance=/home/hckang/ws/newsim/maintenance
if [[ ${1:-} == '__elesim_operation_lock_held_v1' ]]; then
  if [[ ${2:-} != 9 || $# -lt 2 ]]; then
    printf '%s\n' 'invalid internal operation-lock handoff' >&2
    exit 73
  fi
  elesim_operation_fd=9
  shift 2
  if [[ ! -f /proc/$$/fd/$elesim_operation_fd ]] || [[ "$(readlink -- /proc/$$/fd/$elesim_operation_fd 2>/dev/null || true)" != "$elesim_operation_lock" ]]; then
    printf '%s\n' 'operation-lock handoff is missing or points at a different file' >&2
    exit 73
  fi
else
  exec env PYTHONPATH="$elesim_operation_maintenance" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 python3 -B -S -m elesim_setup.operation_lock --lock "$elesim_operation_lock" --fd 9 -- "$0" "$@"
fi
expected_docker_context=default
expected_docker_engine_id=2ee9c1c8-0d97-43a9-82eb-dfef7cda0ae3
unset DOCKER_HOST
export DOCKER_CONTEXT="$expected_docker_context"
actual_docker_engine_id=
for _docker_guard_attempt in {1..5}; do
  if candidate_docker_engine_id="$(docker info --format '{{.ID}}' 2>/dev/null)" && [[ -n $candidate_docker_engine_id ]]; then
    actual_docker_engine_id=$candidate_docker_engine_id
    break
  fi
  sleep 0.2
done
if [[ -z $actual_docker_engine_id ]]; then
  printf 'Unable to connect to the Docker daemon pinned for this installation: context=%s\n' "$expected_docker_context" >&2
  exit 78
fi
if [[ $actual_docker_engine_id != "$expected_docker_engine_id" ]]; then
  printf 'The current Docker daemon differs from the one pinned for this installation.\n' >&2
  printf '  expected: context=%s engine=%s\n' "$expected_docker_context" "$expected_docker_engine_id" >&2
  printf '  actual:   context=%s engine=%s\n' "$DOCKER_CONTEXT" "${actual_docker_engine_id:-unknown}" >&2
  printf '  A daemon reset/recreation requires an explicit reinstall or ownership recovery; automatic rebind is disabled.\n' >&2
  exit 78
fi
expected_compose=/home/hckang/ws/newsim/containers/compose.yaml
expected_composes=(/home/hckang/ws/newsim/containers/compose.yaml)
expected_project=elesim-merry
for container in elesim-merry-pilot elesim-merry-ui elesim-merry-sim elesim-merry-tailscale elesim-merry-coturn elesim-merry-manager elesim-merry-dev; do
  if ! docker container inspect "$container" >/dev/null 2>&1; then
    continue
  fi
  metadata="$(docker container inspect --format '{{ index .Config.Labels "com.docker.compose.project" }}|{{ index .Config.Labels "com.docker.compose.project.config_files" }}' "$container")"
  actual_project="${metadata%%|*}"
  actual_compose="${metadata#*|}"
  compose_match=0
  IFS=',' read -r -a compose_files <<<"$actual_compose"
  for compose_file in "${compose_files[@]}"; do
    for expected_compose in "${expected_composes[@]}"; do
      if [[ "$compose_file" == "$expected_compose" ]]; then
        compose_match=1
        break 2
      fi
    done
  done
  if [[ "$actual_project" != "$expected_project" || $compose_match != 1 ]]; then
    printf 'EleSim fixed container name conflict: %s\n' "$container" >&2
    printf '  existing owner: project=%s compose=%s\n' "$actual_project" "$actual_compose" >&2
    printf '  current install: project=%s compose=%s\n' "$expected_project" "$expected_compose" >&2
    printf "Stop and remove it with the existing install's elesim-down, then retry.\n" >&2
    exit 73
  fi
done
expected_update_uid=1001
actual_update_uid="$(id -u)"
if [[ "$actual_update_uid" != "$expected_update_uid" ]]; then
  printf '%s\n' 'EleSim update must run as the user that owns this installation.' >&2
  printf '  expected UID: %s; current UID: %s\n' "$expected_update_uid" "$actual_update_uid" >&2
  exit 77
fi
release_revision_file=/home/hckang/ws/newsim/maintenance/.bootstrap-source-revision
rm -f -- "$release_revision_file"
recorded_repository=jpyaaa3/elesim
recorded_ref=main
repository="${ELESIM_REPOSITORY:-$recorded_repository}"
ref="${ELESIM_REF:-$recorded_ref}"
if [[ -z "$repository" || -z "$ref" || "$repository" == *[[:space:]]* || "$ref" == *[[:space:]]* ]]; then
  printf '%s\n' 'EleSim update refused: repository/ref must be non-empty single-line values.' >&2
  exit 2
fi
printf '[elesim-update] source=%s@%s\n' "$repository" "$ref"
ELESIM_REPOSITORY="$repository" ELESIM_REF="$ref" ELESIM_INVOCATION_DIR=/home/hckang/ws/newsim ELESIM_SCOPED_UPDATE=1 ELESIM_SOURCE_REVISION_FILE="$release_revision_file" bash /home/hckang/ws/elesim-genesis145-20261029/install-keep-containers.sh --state /home/hckang/ws/newsim/install-state.json update
printf '%s\n' '[genesis145] artifacts refreshed; publication runs separately with container cleanup disabled.'
