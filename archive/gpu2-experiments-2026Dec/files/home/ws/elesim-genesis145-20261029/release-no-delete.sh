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
elesim_expected_install_uuid=3fc3487e-0788-4a76-a152-e485144b0d0b
elesim_expected_project=elesim-merry
elesim_reuse_specs=('sim|elesim/sim:merry-cat|0223ac1a37cdd42e3bfeea1876e492c970f8bad90d2327ca4a6c6f8f4a193296' 'pilot|elesim/pilot:merry-llama|1796ad4621dbc8c0563db8b2ca07ea4e6f6e3c2425f6804bd45e76285f5a6267' 'tools|elesim/tools:merry-crab|4eccc42dacebb6a07b934a69554a92f51fdca7114c3ce9b25400559b22640da1')
elesim_requested_build_services=(sim pilot tools)
elesim_build_services=()
elesim_reuse_image() {
  local elesim_service="$1"
  local elesim_target="$2"
  local elesim_fingerprint="$3"
  local elesim_candidate elesim_candidate_fp elesim_candidate_uuid elesim_candidate_project elesim_candidate_tags
  local elesim_target_id
  while IFS= read -r elesim_candidate; do
    [[ -n "$elesim_candidate" ]] || continue
    elesim_candidate_fp="$(docker image inspect "$elesim_candidate" --format '{{if .Config.Labels}}{{index .Config.Labels "io.elesim.build_fingerprint"}}{{end}}' 2>/dev/null || true)"
    [[ "$elesim_candidate_fp" == "$elesim_fingerprint" ]] || continue
    elesim_candidate_uuid="$(docker image inspect "$elesim_candidate" --format '{{if .Config.Labels}}{{index .Config.Labels "io.elesim.install_uuid"}}{{end}}' 2>/dev/null || true)"
    [[ "$elesim_candidate_uuid" == "$elesim_expected_install_uuid" ]] || continue
    if [[ -n "$elesim_expected_project" && "$elesim_expected_project" != elesim-runtime ]]; then
      elesim_candidate_project="$(docker image inspect "$elesim_candidate" --format '{{if .Config.Labels}}{{index .Config.Labels "com.docker.compose.project"}}{{end}}' 2>/dev/null || true)"
      [[ "$elesim_candidate_project" == "$elesim_expected_project" ]] || continue
    fi
    elesim_candidate_tags="$(docker image inspect "$elesim_candidate" --format '{{range .RepoTags}}{{println .}}{{end}}' 2>/dev/null || true)"
    grep -Fqx -- "$elesim_target" <<< "$elesim_candidate_tags" 2>/dev/null || {
      grep -Fq -- "elesim/$elesim_service:" <<< "$elesim_candidate_tags" 2>/dev/null || continue
    }
    elesim_target_id="$(docker image inspect "$elesim_target" --format '{{.Id}}' 2>/dev/null || true)"
    if [[ "$elesim_target_id" != "$elesim_candidate" ]]; then
      if ! docker tag "$elesim_candidate" "$elesim_target"; then
        printf '[elesim-update] failed to reuse image: %s=%s\n' "$elesim_service" "$elesim_target" >&2
        return 1
      fi
    fi
    printf '[elesim-update] reused unchanged image: %s=%s\n' "$elesim_service" "$elesim_target"
    return 0
  done < <(docker image ls --quiet --no-trunc --filter "label=io.elesim.install_uuid=$elesim_expected_install_uuid" --filter "label=io.elesim.build_fingerprint=$elesim_fingerprint" 2>/dev/null | sort -u)
  return 1
}
for elesim_service in "${elesim_requested_build_services[@]}"; do
  elesim_spec=
  for elesim_candidate_spec in "${elesim_reuse_specs[@]}"; do
    if [[ ${elesim_candidate_spec%%|*} == "$elesim_service" ]]; then elesim_spec=$elesim_candidate_spec; break; fi
  done
  if [[ -n "$elesim_spec" ]]; then
    elesim_target=${elesim_spec#*|}; elesim_target=${elesim_target%%|*}
    elesim_fingerprint=${elesim_spec##*|}
    if elesim_reuse_image "$elesim_service" "$elesim_target" "$elesim_fingerprint"; then continue; fi
  fi
  elesim_build_services+=("$elesim_service")
done
rm -f -- /home/hckang/ws/newsim/maintenance/.build-images
if (( ${#elesim_build_services[@]} )); then
  python3 /home/hckang/ws/newsim/maintenance/elesim_setup/build_progress.py --log-dir /home/hckang/ws/newsim/logs/build --result-file /home/hckang/ws/newsim/maintenance/.build-images --mode "${ELESIM_BUILD_PROGRESS:-compact}" -- /home/hckang/ws/newsim/bin/elesim-compose --progress plain -f /home/hckang/ws/newsim/containers/compose.yaml build "${elesim_build_services[@]}"
else
  printf '%s\n' '[elesim-update] all unchanged images were reused; skipping Docker build.'
fi
python3 /home/hckang/ws/newsim/maintenance/elesim_setup/build_progress.py --write-report --result-file /home/hckang/ws/newsim/maintenance/.build-images --expected-image elesim/sim:merry-cat --expected-image elesim/pilot:merry-llama --expected-image elesim/tools:merry-crab
release_source_revision=git-92eb0cd636f87df4918786a32cc3b63a3b487548
release_snapshot=/home/hckang/ws/newsim/containers/runtime-snapshot
release_state=/home/hckang/ws/newsim/install-state.json
release_install_uuid=3fc3487e-0788-4a76-a152-e485144b0d0b
release_project=elesim-merry
release_platform=
case $(uname -m) in x86_64|amd64) release_platform=linux/amd64 ;; aarch64|arm64) release_platform=linux/arm64 ;; *) printf '%s\n' 'unsupported host architecture for release publication' >&2; exit 64 ;; esac
release_evidence=
umask 077
release_evidence="$(mktemp /home/hckang/ws/newsim/maintenance/.release-evidence.XXXXXX)"
release_evidence_cleanup() { rm -f -- "$release_evidence"; }
trap release_evidence_cleanup EXIT
printf '%s' '{"schema_version":1,"install_uuid":"'"$release_install_uuid"'","project":"'"$release_project"'","platform":"'"$release_platform"'","roles":{' >"$release_evidence"
release_evidence_first=1
release_compose_images="$(/home/hckang/ws/newsim/bin/elesim-compose -f /home/hckang/ws/newsim/containers/compose.yaml config --images 2>/dev/null || true)"
for release_role in sim pilot; do
  release_image=
  while IFS= read -r release_candidate; do
    if [[ $release_candidate == "elesim/$release_role:"* ]]; then release_image=$release_candidate; break; fi
  done <<< "$release_compose_images"
  if [[ ! $release_image =~ ^elesim/(pilot|sim|ui):([0-9a-f]{32}-[0-9a-f]{64}|[a-z]{2,16}(_[a-z]{2,16}|[0-9]{0,6})-[a-z]{2,16}(_[a-z]{2,16}|[0-9]{0,6}))$ || $release_image != "elesim/$release_role:"* ]]; then printf 'invalid scoped image for role %s\n' "$release_role" >&2; exit 70; fi
  release_entry="$(docker image inspect --format '{"image_reference":"'"$release_image"'","image_id":{{json .Id}},"install_uuid":{{json (index .Config.Labels "io.elesim.install_uuid")}},"build_fingerprint":{{json (index .Config.Labels "io.elesim.build_fingerprint")}},"project":{{json (index .Config.Labels "com.docker.compose.project")}}}' "$release_image")"
  [[ $release_entry == *'\n'* ]] && { printf '%s\n' 'invalid Docker evidence' >&2; exit 70; }
  if (( release_evidence_first )); then release_evidence_first=0; else printf '%s' ',' >>"$release_evidence"; fi
  printf '"%s":%s' "$release_role" "$release_entry" >>"$release_evidence"
done
printf '%s\n' '}}' >>"$release_evidence"
release_publication_result="$(/home/hckang/ws/newsim/bin/elesim-compose -f /home/hckang/ws/newsim/containers/compose.yaml run --no-deps --name elesim-merry-genesis145-publish-92eb0cd tools elesim-setup --state "$release_state" release publish --source-revision "$release_source_revision" --snapshot "$release_snapshot" --evidence "$release_evidence")"
release_path="$(python3 -c 'import json,sys; value=json.load(sys.stdin); path=value.get("release_path") if isinstance(value, dict) else None; print(path) if isinstance(path, str) and path else sys.exit(2)' <<< "$release_publication_result")"
release_already_published="$(python3 -c 'import json,sys; value=json.load(sys.stdin); print("yes" if isinstance(value, dict) and value.get("already_published") is True else "no")' <<< "$release_publication_result")"
if [[ $release_already_published == yes ]]; then
  printf '[elesim-update] already current: unchanged inputs; existing immutable release reused (no new release published): %s\n' "$release_path"
else
  printf '[elesim-update] release published: %s\n' "$release_path"
fi
trap - EXIT
release_evidence_cleanup
printf '%s\n' '[genesis145] automatic image/container collection skipped by user request.'
if [[ -s /home/hckang/ws/newsim/maintenance/.build-images && ! -L /home/hckang/ws/newsim/maintenance/.build-images ]]; then
  if [[ -t 1 ]]; then printf '\033[38;5;216m'; fi
  cat -- /home/hckang/ws/newsim/maintenance/.build-images
  if [[ -t 1 ]]; then printf '\033[0m'; fi
fi
