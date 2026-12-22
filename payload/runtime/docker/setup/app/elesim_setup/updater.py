"""Render the host-side self-update wrapper for an owned EleSim install."""

from __future__ import annotations

import os
import re
import shlex
from pathlib import Path
from typing import Mapping, Sequence

from .operation_lock import LOCK_MARKER, render_lock_preamble
from .state import DEFAULT_SOURCE_REF, DEFAULT_SOURCE_REPOSITORY


_LOCAL_IMAGE = re.compile(r"^elesim/[a-z0-9][a-z0-9_.-]{0,127}:local$")
_INSTALL_IMAGE = re.compile(
    r"^elesim/[a-z0-9][a-z0-9_.-]{0,127}:([0-9a-f]{32})-([0-9a-f]{64})$"
)
_NAMED_IMAGE = re.compile(
    r"^elesim/[a-z0-9][a-z0-9_.-]{0,127}:([a-z]{2,16}(?:_[a-z]{2,16}|[0-9]{0,6}))-([a-z]{2,16}(?:_[a-z]{2,16}|[0-9]{0,6}))$"
)
_READABLE_NAME = re.compile(r"[a-z]{2,16}(?:_[a-z]{2,16}|[0-9]{0,6})\Z")
_SOURCE_REVISION = re.compile(r"(?:git-[0-9a-f]{40}|sha256-[0-9a-f]{64})$")
_BUILD_FINGERPRINT = re.compile(r"[0-9a-f]{64}$")


def render_compose_build_progress(prefix: Path) -> str:
    """Catch Compose image pulls/builds from an already-running old wrapper.

    Keep non-TTY manager streams raw by default; new update/release wrappers
    explicitly choose compact mode. ``pull`` and ``up --build`` are included
    for sidecar updates and the persistent developer attachment. ``run
    --build`` is included for the connection manager. Plain run/exec/login
    commands remain untouched.
    """
    helper = shlex.quote(str(prefix / "maintenance/elesim_setup/build_progress.py"))
    logs = shlex.quote(str(prefix / "logs/build"))
    return (
        'if [[ ${ELESIM_PROGRESS_ACTIVE:-0} != 1 ]]; then\n'
        '  progress_args=("$@")\n'
        '  while (( ${#progress_args[@]} )); do\n'
        '    case ${progress_args[0]} in\n'
        '      -f|--file|-p|--project-name|--profile|--project-directory|--env-file|--progress|--ansi|--parallel)\n'
        '        progress_args=("${progress_args[@]:2}") ;;\n'
        '      --*=*|--all-resources|--compatibility|--dry-run)\n'
        '        progress_args=("${progress_args[@]:1}") ;;\n'
        '      build)\n'
        f'        exec python3 {helper} --log-dir {logs} -- "${{elesim_build_guard[@]}}" docker compose "$@" ;;\n'
        '      pull)\n'
        f'        exec python3 {helper} --log-dir {logs} --title "Docker image pull" -- docker compose "$@" ;;\n'
        '      up)\n'
        '        for progress_arg in "${progress_args[@]:1}"; do\n'
        '          if [[ $progress_arg == --build ]]; then\n'
        f'            exec python3 {helper} --log-dir {logs} -- docker compose "$@"\n'
        '          fi\n'
        '        done\n'
        '        break\n'
        '        ;;\n'
        '      run)\n'
        '        for progress_arg in "${progress_args[@]:1}"; do\n'
        '          if [[ $progress_arg == --build ]]; then\n'
        f'            exec python3 {helper} --log-dir {logs} --title "Connection manager image build" --notice-prefix "[connection-manager]" -- docker compose "$@"\n'
        '          fi\n'
        '        done\n'
        '        break\n'
        '        ;;\n'
        '      *) break ;;\n'
        '    esac\n'
        '  done\n'
        'fi\n'
    )


def _image_belongs_to_install(image: str, install_uuid: str, install_name: str = "") -> bool:
    if _LOCAL_IMAGE.fullmatch(image):
        return True
    match = _INSTALL_IMAGE.fullmatch(image)
    if match is not None:
        return match.group(1) == install_uuid.replace("-", "")
    named = _NAMED_IMAGE.fullmatch(image)
    return bool(install_name and named is not None and named.group(1) == install_name)


def render_update_wrapper(
    *,
    prefix: Path,
    state_path: Path,
    compose: Path | None = None,
    compose_wrapper: Path | None = None,
    build_services: Sequence[str] = (),
    build_image_specs: Mapping[str, tuple[str, str]] | None = None,
    preamble: str = "",
    repository: str | None = None,
    ref: str | None = None,
    runtime_uid: int | None = None,
    install_uuid: str | None = None,
    install_name: str = "",
    project: str | None = None,
    owned_images: Sequence[str] = (),
    runtime_snapshot: Path | None = None,
    source_revision: str | None = None,
    publish_roles: Sequence[str] = (),
    fetch_source: bool = True,
    build_progress: bool = False,
    cleanup_images: bool = False,
) -> str:
    if runtime_uid is not None and (
        isinstance(runtime_uid, bool) or not isinstance(runtime_uid, int) or runtime_uid < 0
    ):
        raise ValueError("runtime_uid must be a non-negative integer")
    if install_uuid is not None:
        install_uuid = str(install_uuid).strip()
        if not install_uuid or any(
            ch.isspace() or ch in {"'", '"', "\\", "\x00"}
            for ch in install_uuid
        ):
            raise ValueError("install_uuid must be a non-empty shell-safe value")
    install_name = str(install_name or "").strip()
    if install_name and _READABLE_NAME.fullmatch(install_name) is None:
        raise ValueError("install_name must be a lowercase word with an optional numeric suffix or a legacy two-word name")
    normalized_owned_images = tuple(str(value).strip() for value in owned_images)
    if len(set(normalized_owned_images)) != len(normalized_owned_images):
        raise ValueError("owned_images must not contain duplicates")
    if any(value.startswith("elesim/dev:") for value in normalized_owned_images):
        raise ValueError("development images must not enter automatic update cleanup")
    if install_uuid is not None and any(
        not _image_belongs_to_install(value, install_uuid, install_name)
        for value in normalized_owned_images
    ):
        raise ValueError(
            "owned_images must contain legacy :local or current-install immutable names"
        )
    if normalized_owned_images and install_uuid is None:
        raise ValueError("owned_images requires install_uuid")
    normalized_build_services = tuple(str(value).strip() for value in build_services)
    if any(not value or any(ch.isspace() or ch in {"'", '"', "\\", "\x00"} for ch in value)
           for value in normalized_build_services):
        raise ValueError("build_services must contain shell-safe service names")
    if len(set(normalized_build_services)) != len(normalized_build_services):
        raise ValueError("build_services must not contain duplicates")
    normalized_build_image_specs: tuple[tuple[str, str, str], ...] = ()
    if build_image_specs:
        specs: list[tuple[str, str, str]] = []
        for service, raw_spec in build_image_specs.items():
            service = str(service).strip()
            if not service or any(ch.isspace() or ch in {"'", '"', "\\", "\x00"} for ch in service):
                raise ValueError("build_image_specs contains an invalid service name")
            try:
                image, fingerprint = raw_spec
            except (TypeError, ValueError) as exc:
                raise ValueError("build_image_specs values must be (image, fingerprint) pairs") from exc
            image = str(image).strip()
            fingerprint = str(fingerprint).strip()
            if not _BUILD_FINGERPRINT.fullmatch(fingerprint):
                raise ValueError(f"invalid build fingerprint for {service!r}")
            if not image.startswith(f"elesim/{service}:") or not (
                _LOCAL_IMAGE.fullmatch(image)
                or _INSTALL_IMAGE.fullmatch(image)
                or _NAMED_IMAGE.fullmatch(image)
            ):
                raise ValueError(f"invalid build image for {service!r}: {image!r}")
            if install_uuid is not None and not _image_belongs_to_install(
                image, install_uuid, install_name
            ):
                raise ValueError(
                    f"build image does not belong to the current install for {service!r}"
                )
            specs.append((service, image, fingerprint))
        normalized_build_image_specs = tuple(specs)
    if project is None and install_uuid is not None:
        project = "elesim-runtime-" + install_uuid.replace("-", "")
    if project is not None:
        project = str(project).strip()
        if not project or any(ch.isspace() or ch in {"'", '"', "\\", "\x00"} for ch in project):
            raise ValueError("project must be a non-empty shell-safe value")
    normalized_publish_roles = tuple(str(role).strip() for role in publish_roles)
    if runtime_snapshot is not None:
        if install_uuid is None:
            raise ValueError("runtime_snapshot requires install_uuid")
        if not normalized_publish_roles:
            raise ValueError("runtime_snapshot requires publish_roles")
        if len(set(normalized_publish_roles)) != len(normalized_publish_roles):
            raise ValueError("publish_roles must not contain duplicates")
        if any(role not in {"pilot", "sim", "ui"} for role in normalized_publish_roles):
            raise ValueError("publish_roles contains an unsupported runtime role")
        if source_revision is not None and not _SOURCE_REVISION.fullmatch(str(source_revision)):
            raise ValueError(
                "scoped release publication requires canonical ELESIM_SOURCE_REVISION"
            )
        if not fetch_source and source_revision is None:
            raise ValueError(
                "a release wrapper must embed its authenticated source revision"
            )
        if normalized_owned_images:
            raise ValueError(
                "immutable release updates must preserve historical image IDs"
            )
    recorded_repository = (
        os.environ.get("ELESIM_REPOSITORY", DEFAULT_SOURCE_REPOSITORY)
        if repository is None
        else repository
    ).strip()
    recorded_ref = (
        os.environ.get("ELESIM_REF", DEFAULT_SOURCE_REF) if ref is None else ref
    ).strip()
    if not recorded_repository or not recorded_ref or any(
        "\n" in value or "\r" in value or any(ch.isspace() for ch in value)
        for value in (recorded_repository, recorded_ref)
    ):
        raise ValueError("update repository/ref must be non-empty single-line values")

    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        *(
            render_lock_preamble(
                lock_path=prefix / "instances" / ".locks" / "install.lock",
                maintenance_root=prefix / "maintenance",
            )
            if runtime_snapshot is not None
            else ()
        ),
        preamble.rstrip("\n"),
        *(
            [
                f"expected_update_uid={shlex.quote(str(runtime_uid))}",
                'actual_update_uid="$(id -u)"',
                'if [[ "$actual_update_uid" != "$expected_update_uid" ]]; then',
                "  printf '%s\\n' 'EleSim update must run as the user that owns this installation.' >&2",
                '  printf \'  expected UID: %s; current UID: %s\\n\' "$expected_update_uid" "$actual_update_uid" >&2',
                "  exit 77",
                "fi",
            ]
            if runtime_uid is not None
            else []
        ),
    ]
    revision_file = prefix / "maintenance" / ".bootstrap-source-revision"
    if runtime_snapshot is not None and fetch_source:
        # The bootstrap runs in a short-lived child process.  Its authenticated
        # revision therefore cannot be returned through the child's
        # environment.  Remove any previous handoff before fetching so a
        # failed/partial bootstrap can never make the following publication
        # reuse an old revision.
        lines.extend(
            (
                "release_revision_file=" + shlex.quote(str(revision_file)),
                'rm -f -- "$release_revision_file"',
            )
        )
    if fetch_source:
        lines.extend(
            (
                f"recorded_repository={shlex.quote(recorded_repository)}",
                f"recorded_ref={shlex.quote(recorded_ref)}",
                'repository="${ELESIM_REPOSITORY:-$recorded_repository}"',
                'ref="${ELESIM_REF:-$recorded_ref}"',
                'if [[ -z "$repository" || -z "$ref" || "$repository" == *[[:space:]]* || "$ref" == *[[:space:]]* ]]; then',
                '  printf \'%s\\n\' \'EleSim update refused: repository/ref must be non-empty single-line values.\' >&2',
                "  exit 2",
                "fi",
                'printf \'[elesim-update] source=%s@%s\\n\' "$repository" "$ref"',
            )
        )
        raw_url = (
            '"https://raw.githubusercontent.com/${repository}/${ref}/'
            'installer/install.sh"'
        )
        lines.extend(
            (
                f"curl -fsSL {raw_url} | "
                f"ELESIM_REPOSITORY=\"$repository\" ELESIM_REF=\"$ref\" "
                f"ELESIM_INVOCATION_DIR={shlex.quote(str(prefix))} "
                + (
                    'ELESIM_SCOPED_UPDATE=1 '
                    'ELESIM_SOURCE_REVISION_FILE="$release_revision_file" '
                    if runtime_snapshot is not None
                    else ""
                )
                + "bash -s -- "
                f"--state {shlex.quote(str(state_path))} update",
            )
        )
    if fetch_source and runtime_snapshot is not None:
        # Bootstrap has replaced the generated release command. Never finish
        # publication with this process's pre-update role/tag/schema rules.
        # Carry the already-held lock through exec to avoid reacquiring it.
        lines.append(
            "exec " + shlex.quote(str(prefix / "bin" / "elesim-release")
                                    if compose_wrapper is None
                                    else str(compose_wrapper.parent / "elesim-release"))
            + " " + shlex.quote(LOCK_MARKER) + " 9"
        )
        return "\n".join(lines) + "\n"
    if compose is not None:
        compose_command = (
            shlex.quote(str(compose_wrapper))
            if compose_wrapper is not None
            else "docker compose"
        )
        services = " ".join(shlex.quote(value) for value in normalized_build_services)
        suffix = f" {services}" if services else ""
        build_line = (
            f"{compose_command} --progress plain "
            f"-f {shlex.quote(str(compose))} build{suffix}"
        )
        if normalized_build_image_specs:
            # Release aliases are stable for the same authenticated inputs.
            # Reuse an image only when all ownership labels and the
            # role-specific context fingerprint match exactly.
            rendered_specs = " ".join(
                shlex.quote("|".join(spec)) for spec in normalized_build_image_specs
            )
            rendered_services = " ".join(
                shlex.quote(value) for value in normalized_build_services
            )
            image_project = project or ""
            lines.extend(
                (
                    f"elesim_expected_install_uuid={shlex.quote(install_uuid or '')}",
                    f"elesim_expected_project={shlex.quote(image_project)}",
                    f"elesim_reuse_specs=({rendered_specs})",
                    f"elesim_requested_build_services=({rendered_services})",
                    "elesim_build_services=()",
                    "elesim_reuse_image() {",
                    "  local elesim_service=\"$1\"",
                    "  local elesim_target=\"$2\"",
                    "  local elesim_fingerprint=\"$3\"",
                    "  local elesim_candidate elesim_candidate_fp elesim_candidate_uuid elesim_candidate_project elesim_candidate_tags",
                    "  local elesim_target_id",
                    "  elesim_target_id=\"$(docker image inspect \"$elesim_target\" --format '{{.Id}}' 2>/dev/null || true)\"",
                    "  while IFS= read -r elesim_candidate; do",
                    "    [[ -n \"$elesim_candidate\" ]] || continue",
                    '    [[ "$elesim_target" == *:local || -z "$elesim_target_id" || "$elesim_target_id" == "$elesim_candidate" ]] || continue',
                    "    elesim_candidate_fp=\"$(docker image inspect \"$elesim_candidate\" --format '{{if .Config.Labels}}{{index .Config.Labels \"io.elesim.build_fingerprint\"}}{{end}}' 2>/dev/null || true)\"",
                    "    [[ \"$elesim_candidate_fp\" == \"$elesim_fingerprint\" ]] || continue",
                    "    elesim_candidate_uuid=\"$(docker image inspect \"$elesim_candidate\" --format '{{if .Config.Labels}}{{index .Config.Labels \"io.elesim.install_uuid\"}}{{end}}' 2>/dev/null || true)\"",
                    "    [[ \"$elesim_candidate_uuid\" == \"$elesim_expected_install_uuid\" ]] || continue",
                    "    if [[ -n \"$elesim_expected_project\" && \"$elesim_expected_project\" != elesim-runtime ]]; then",
                    "      elesim_candidate_project=\"$(docker image inspect \"$elesim_candidate\" --format '{{if .Config.Labels}}{{index .Config.Labels \"com.docker.compose.project\"}}{{end}}' 2>/dev/null || true)\"",
                    "      [[ \"$elesim_candidate_project\" == \"$elesim_expected_project\" ]] || continue",
                    "    fi",
                    "    elesim_candidate_tags=\"$(docker image inspect \"$elesim_candidate\" --format '{{range .RepoTags}}{{println .}}{{end}}' 2>/dev/null || true)\"",
                    "    grep -Fqx -- \"$elesim_target\" <<< \"$elesim_candidate_tags\" 2>/dev/null || {",
                    "      grep -Fq -- \"elesim/$elesim_service:\" <<< \"$elesim_candidate_tags\" 2>/dev/null || continue",
                    "    }",
                    "    if [[ \"$elesim_target_id\" != \"$elesim_candidate\" ]]; then",
                    "      if ! docker tag \"$elesim_candidate\" \"$elesim_target\"; then",
                    "        printf '[elesim-update] failed to reuse image: %s=%s\\n' \"$elesim_service\" \"$elesim_target\" >&2",
                    "        return 1",
                    "      fi",
                    "    fi",
                    "    printf '[elesim-update] reused unchanged image: %s=%s\\n' \"$elesim_service\" \"$elesim_target\"",
                    "    return 0",
                    "  done < <(docker image ls --quiet --no-trunc --filter \"label=io.elesim.install_uuid=$elesim_expected_install_uuid\" --filter \"label=io.elesim.build_fingerprint=$elesim_fingerprint\" 2>/dev/null | sort -u)",
                    '  if [[ "$elesim_target" != *:local && -n "$elesim_target_id" ]]; then',
                    '    printf "Existing image failed reuse validation: %s\\n" "$elesim_target" >&2',
                    '    exit 1',
                    '  fi',
                    "  return 1",
                    "}",
                    "for elesim_service in \"${elesim_requested_build_services[@]}\"; do",
                    "  elesim_spec=",
                    "  for elesim_candidate_spec in \"${elesim_reuse_specs[@]}\"; do",
                    "    if [[ ${elesim_candidate_spec%%|*} == \"$elesim_service\" ]]; then elesim_spec=$elesim_candidate_spec; break; fi",
                    "  done",
                    "  if [[ -n \"$elesim_spec\" ]]; then",
                    "    elesim_target=${elesim_spec#*|}; elesim_target=${elesim_target%%|*}",
                    "    elesim_fingerprint=${elesim_spec##*|}",
                    "    if elesim_reuse_image \"$elesim_service\" \"$elesim_target\" \"$elesim_fingerprint\"; then continue; fi",
                    "  fi",
                    "  elesim_build_services+=(\"$elesim_service\")",
                    "done",
                )
            )
            if build_progress:
                image_report = prefix / "maintenance/.build-images"
                lines.extend(
                    (
                        f"rm -f -- {shlex.quote(str(image_report))}",
                        "if (( ${#elesim_build_services[@]} )); then",
                        f"  python3 {shlex.quote(str(prefix / 'maintenance/elesim_setup/build_progress.py'))} "
                        f"--log-dir {shlex.quote(str(prefix / 'logs/build'))} "
                        f"--result-file {shlex.quote(str(image_report))} "
                        '--mode "${ELESIM_BUILD_PROGRESS:-compact}" -- '
                        f"{compose_command} --progress plain -f {shlex.quote(str(compose))} build \"${{elesim_build_services[@]}}\"",
                        "else",
                        "  printf '%s\\n' '[elesim-update] all unchanged images were reused; skipping Docker build.'",
                        "fi",
                    )
                )
            else:
                lines.extend(
                    (
                        "if (( ${#elesim_build_services[@]} )); then",
                        f"  {compose_command} --progress plain -f {shlex.quote(str(compose))} build \"${{elesim_build_services[@]}}\"",
                        "else",
                        "  printf '%s\\n' '[elesim-update] all unchanged images were reused; skipping Docker build.'",
                        "fi",
                    )
                )
            build_line = None
        elif build_progress:
            image_report = prefix / "maintenance/.build-images"
            build_line = (
                f"rm -f -- {shlex.quote(str(image_report))}; "
                f"python3 {shlex.quote(str(prefix / 'maintenance/elesim_setup/build_progress.py'))} "
                f"--log-dir {shlex.quote(str(prefix / 'logs/build'))} "
                f"--result-file {shlex.quote(str(image_report))} "
                '--mode "${ELESIM_BUILD_PROGRESS:-compact}" -- ' + build_line
            )
        if normalized_owned_images:
            # Compose retags a rebuilt service image and leaves the previous
            # image ID dangling. Capture only the exact non-dev tagged IDs
            # that existed before this update, then remove an old ID only when
            # it carries this install's label, has no remaining repository
            # tag, and no container (running or stopped) still references it.
            # A daemon-wide dangling sweep cannot distinguish historical dev
            # images from release images, so never perform one here.
            rendered_images = " ".join(
                shlex.quote(value) for value in normalized_owned_images
            )
            lines.extend(
                (
                    f"elesim_owned_images=({rendered_images})",
                    f"elesim_expected_install_uuid={shlex.quote(install_uuid or '')}",
                    "elesim_previous_image_names=()",
                    "elesim_previous_image_ids=()",
                    "for elesim_image_name in \"${elesim_owned_images[@]}\"; do",
                    "  elesim_image_id=\"$(docker image inspect \"$elesim_image_name\" --format '{{.Id}}' 2>/dev/null || true)\"",
                    "  if [[ -n \"$elesim_image_id\" ]]; then",
                    "    elesim_previous_image_names+=(\"$elesim_image_name\")",
                    "    elesim_previous_image_ids+=(\"$elesim_image_id\")",
                    "  fi",
                    "done",
                    "elesim_cleanup_owned_dangling_image() {",
                    "  local elesim_image_id=\"$1\"",
                    "  local elesim_image_tags",
                    "  local elesim_real_image_tags",
                    "  local elesim_image_install_uuid",
                    "  if [[ -z \"$elesim_image_id\" ]]; then",
                    "    return",
                    "  fi",
                    "  elesim_image_tags=\"$(docker image inspect \"$elesim_image_id\" --format '{{range .RepoTags}}{{println .}}{{end}}' 2>/dev/null || true)\"",
                    "  elesim_real_image_tags=\"${elesim_image_tags//<none>:<none>/}\"",
                    "  if [[ \"$elesim_real_image_tags\" =~ [^[:space:]] ]]; then",
                    "    return",
                    "  fi",
                    "  elesim_image_install_uuid=\"$(docker image inspect \"$elesim_image_id\" --format '{{if .Config.Labels}}{{index .Config.Labels \"io.elesim.install_uuid\"}}{{end}}' 2>/dev/null || true)\"",
                    "  if [[ \"$elesim_image_install_uuid\" != \"$elesim_expected_install_uuid\" ]]; then",
                    "    return",
                    "  fi",
                    "  if [[ -n \"$(docker ps -aq --filter \"ancestor=$elesim_image_id\" 2>/dev/null || true)\" ]]; then",
                    "    printf '[elesim-update] preserving previous image: %s (still referenced by an existing container)\\n' \"$elesim_image_id\" >&2",
                    "    return",
                    "  fi",
                    "  if ! docker image rm \"$elesim_image_id\" >/dev/null; then",
                    "    printf '[elesim-update] failed to remove previous image: %s\\n' \"$elesim_image_id\" >&2",
                    "  fi",
                    "}",
                )
            )
        if build_line is not None:
            lines.append(build_line)
        if compose is not None and build_progress and normalized_build_image_specs:
            # BuildKit reports only services it actually rebuilt.  Reused
            # services still have a new readable tag in the generated
            # Compose file, so replace the transient build report with the
            # complete selected image set before the final summary is shown.
            report_images = tuple(
                image
                for _service, image, _fingerprint in normalized_build_image_specs
                if _NAMED_IMAGE.fullmatch(image)
            )
            if report_images:
                image_report = prefix / "maintenance/.build-images"
                report_arguments = " ".join(
                    f"--expected-image {shlex.quote(image)}"
                    for image in report_images
                )
                lines.append(
                    f"python3 {shlex.quote(str(prefix / 'maintenance/elesim_setup/build_progress.py'))} "
                    f"--write-report --result-file {shlex.quote(str(image_report))} "
                    f"{report_arguments}"
                )
        if normalized_owned_images:
            lines.extend(
                (
                    "for elesim_image_index in \"${!elesim_previous_image_names[@]}\"; do",
                    "  elesim_image_name=\"${elesim_previous_image_names[$elesim_image_index]}\"",
                    "  elesim_old_image_id=\"${elesim_previous_image_ids[$elesim_image_index]}\"",
                    "  elesim_new_image_id=\"$(docker image inspect \"$elesim_image_name\" --format '{{.Id}}' 2>/dev/null || true)\"",
                    "  if [[ -z \"$elesim_new_image_id\" || \"$elesim_new_image_id\" == \"$elesim_old_image_id\" ]]; then",
                    "    continue",
                    "  fi",
                    "  elesim_cleanup_owned_dangling_image \"$elesim_old_image_id\"",
                    "done",
                )
            )
    if compose is None:
        lines.append("printf '%s\\n' '[elesim-update] update completed.'")
    elif runtime_snapshot is None:
        lines.extend(
            (
                "printf '%s\\n' '[elesim-update] update and incremental image build completed.'",
                "printf '%s\\n' '[elesim-update] running containers were not replaced; run elesim-up to apply.'",
            )
        )
    if runtime_snapshot is not None:
        lines.extend(
            _render_release_publish_lines(
                compose=compose,
                compose_wrapper=compose_wrapper,
                state_path=state_path,
                runtime_snapshot=runtime_snapshot,
                source_revision=(None if source_revision is None else str(source_revision)),
                source_revision_file=(revision_file if fetch_source else None),
                install_uuid=str(install_uuid),
                roles=normalized_publish_roles,
                prefix=prefix,
                project=project or "",
                install_name=install_name,
            )
        )
        lines.extend(
            (
            )
        )
        if cleanup_images:
            lines.append(
                f"PYTHONNOUSERSITE=1 PYTHONPATH={shlex.quote(str(prefix / 'maintenance'))} python3 -B -S -m elesim_setup.image_cleanup "
                f"--prefix {shlex.quote(str(prefix))} --lock-fd 9 >/dev/null"
        )
    if compose is not None and cleanup_images and (runtime_snapshot is not None or fetch_source):
        collector = prefix / "maintenance/elesim_setup/source_retention.py"
        lines.append(f"python3 -I {shlex.quote(str(collector))} {shlex.quote(str(state_path))}")
    if compose is not None and build_progress:
        image_report = prefix / "maintenance/.build-images"
        lines.extend(
            (
                f"if [[ -s {shlex.quote(str(image_report))} && ! -L {shlex.quote(str(image_report))} ]]; then",
                "  if [[ -t 1 ]]; then printf '\\033[38;5;216m'; fi",
                f"  cat -- {shlex.quote(str(image_report))}",
                "  if [[ -t 1 ]]; then printf '\\033[0m'; fi",
                "fi",
            )
        )
    lines.append("")
    return "\n".join(lines)


def _render_floor_numba_install(prefix: Path) -> str:
    return r'''
release_sim_id="$(python3 -c '
import json, re, sys
with open(sys.argv[1], encoding="utf-8") as handle:
    sim = json.load(handle)["roles"]["sim"]
image_id = sim["image_id"]
if (sim["install_uuid"] != sys.argv[2] or sim["project"] != sys.argv[3]
        or not re.fullmatch(r"sha256:[0-9a-f]{64}", image_id)):
    sys.exit("invalid Sim image ownership for floor cache preparation")
print(image_id)
' "$release_evidence" "$release_install_uuid" "$release_project")"
''' + (
        f"PYTHONPATH={shlex.quote(str(prefix / 'maintenance'))} PYTHONNOUSERSITE=1 "
        "python3 -B -S -m elesim_setup.sim_quadrants_install --numba "
        f'{shlex.quote(str(prefix))} "$release_sim_id" || exit 70'
    )


def _render_release_publish_lines(
    *,
    compose: Path,
    compose_wrapper: Path | None,
    state_path: Path,
    runtime_snapshot: Path,
    source_revision: str | None,
    source_revision_file: Path | None,
    install_uuid: str,
    roles: Sequence[str],
    prefix: Path,
    project: str = "",
    install_name: str = "",
) -> tuple[str, ...]:
    """Render the bounded host-to-tools release publication handoff.

    Docker is queried on the host because the tools service intentionally has
    no Docker socket.  Only IDs and the three ownership labels are serialized;
    the tools-side publisher validates the complete evidence before writing a
    release.  The temporary file is created below the installation prefix and
    is private even when a caller has an unusual umask.
    """

    compose_command = (
        shlex.quote(str(compose_wrapper))
        if compose_wrapper is not None
        else "docker compose"
    )
    compose_prefix = f"{compose_command} -f {shlex.quote(str(compose))}"
    specs = " ".join(shlex.quote(role) for role in roles)
    if not project:
        project = "elesim-runtime-" + install_uuid.replace("-", "")
    revision_lines: tuple[str, ...]
    if source_revision is not None:
        revision_lines = ("release_source_revision=" + shlex.quote(source_revision),)
    elif source_revision_file is not None:
        revision_lines = (
            "release_revision_file=" + shlex.quote(str(source_revision_file)),
            'if [[ -L "$release_revision_file" || ! -f "$release_revision_file" ]]; then printf \'%s\\n\' \'authenticated source revision handoff is missing\' >&2; exit 64; fi',
            'release_source_revision="$(<"$release_revision_file")"',
            'if [[ ! $release_source_revision =~ ^(git-[0-9a-f]{40}|sha256-[0-9a-f]{64})$ ]]; then printf \'%s\\n\' \'authenticated source revision handoff is invalid\' >&2; exit 64; fi',
        )
    else:
        raise ValueError("release publication requires an authenticated source revision")
    return (
        *revision_lines,
        "release_snapshot=" + shlex.quote(str(runtime_snapshot)),
        "release_state=" + shlex.quote(str(state_path)),
        "release_install_uuid=" + shlex.quote(install_uuid),
        "release_project=" + shlex.quote(project),
        "release_platform=",
        "case $(uname -m) in x86_64|amd64) release_platform=linux/amd64 ;; aarch64|arm64) release_platform=linux/arm64 ;; *) printf '%s\\n' 'unsupported host architecture for release publication' >&2; exit 64 ;; esac",
        "release_evidence=",
        "umask 077",
        "release_evidence=\"$(mktemp " + shlex.quote(str(prefix / 'maintenance/.release-evidence.XXXXXX')) + ")\"",
        "release_evidence_cleanup() { rm -f -- \"$release_evidence\"; }",
        "trap release_evidence_cleanup EXIT",
        "printf '%s' '{\"schema_version\":1,\"install_uuid\":\"'\"$release_install_uuid\"'\",\"project\":\"'\"$release_project\"'\",\"platform\":\"'\"$release_platform\"'\",\"roles\":{' >\"$release_evidence\"",
        "release_evidence_first=1",
        f"release_compose_images=\"$({compose_prefix} config --images 2>/dev/null || true)\"",
        "for release_role in " + specs + "; do",
        "  release_image=",
        "  while IFS= read -r release_candidate; do",
        "    if [[ $release_candidate == \"elesim/$release_role:\"* ]]; then release_image=$release_candidate; break; fi",
        "  done <<< \"$release_compose_images\"",
        "  if [[ ! $release_image =~ ^elesim/(pilot|sim|ui):([0-9a-f]{32}-[0-9a-f]{64}|[a-z]{2,16}(_[a-z]{2,16}|[0-9]{0,6})-[a-z]{2,16}(_[a-z]{2,16}|[0-9]{0,6}))$ || $release_image != \"elesim/$release_role:\"* ]]; then printf 'invalid scoped image for role %s\\n' \"$release_role\" >&2; exit 70; fi",
        "  release_entry=\"$(docker image inspect --format '{\"image_reference\":\"'\"$release_image\"'\",\"image_id\":{{json .Id}},\"install_uuid\":{{json (index .Config.Labels \"io.elesim.install_uuid\")}},\"build_fingerprint\":{{json (index .Config.Labels \"io.elesim.build_fingerprint\")}},\"project\":{{json (index .Config.Labels \"com.docker.compose.project\")}}}' \"$release_image\")\"",
        "  [[ $release_entry == *'\\n'* ]] && { printf '%s\\n' 'invalid Docker evidence' >&2; exit 70; }",
        "  if (( release_evidence_first )); then release_evidence_first=0; else printf '%s' ',' >>\"$release_evidence\"; fi",
        "  printf '\"%s\":%s' \"$release_role\" \"$release_entry\" >>\"$release_evidence\"",
        "done",
        "printf '%s\\n' '}}' >>\"$release_evidence\"",
        *(
            (f"if ! {compose_prefix} config --format json pilot | "
             f"PYTHONPATH={shlex.quote(str(prefix / 'maintenance'))} PYTHONNOUSERSITE=1 "
             "python3 -B -S -m elesim_setup.pilot_curobo_install "
             f'{shlex.quote(str(prefix))} "$release_snapshot" "$release_evidence" '
             '"$release_install_uuid" "$release_project"; then',
             "  printf '%s\\n' '[elesim-update] Pilot cache unavailable; cuRobo will warm up on startup' >&2",
             "fi")
            if "pilot" in roles else ()
        ),
        *((_render_floor_numba_install(prefix),) if "sim" in roles else ()),
        *(
            (f"if ! {compose_prefix} config --format json sim | "
             f"PYTHONPATH={shlex.quote(str(prefix / 'maintenance'))} PYTHONNOUSERSITE=1 "
             "python3 -B -S -m elesim_setup.sim_quadrants_install "
             f"{shlex.quote(str(prefix))} \"$release_snapshot\" \"$release_sim_id\"; then",
             "  printf '%s\\n' '[elesim-update] Sim Quadrants warmup unavailable; kernels will compile on startup' >&2",
             "fi")
            if "sim" in roles else ()
        ),
        "release_publication_result=\"$("
        f"{compose_prefix} run --rm --no-deps tools elesim-setup --state \"$release_state\" release publish --source-revision \"$release_source_revision\" --snapshot \"$release_snapshot\" --evidence \"$release_evidence\""
        ")\"",
        "release_path=\"$(python3 -c 'import json,sys; value=json.load(sys.stdin); path=value.get(\"release_path\") if isinstance(value, dict) else None; print(path) if isinstance(path, str) and path else sys.exit(2)' <<< \"$release_publication_result\")\"",
        "release_already_published=\"$(python3 -c 'import json,sys; value=json.load(sys.stdin); print(\"yes\" if isinstance(value, dict) and value.get(\"already_published\") is True else \"no\")' <<< \"$release_publication_result\")\"",
        "if [[ $release_already_published == yes ]]; then",
        "  printf '[elesim-update] already current: unchanged inputs; existing immutable release reused (no new release published): %s\\n' \"$release_path\"",
        "else",
        "  printf '[elesim-update] release published: %s\\n' \"$release_path\"",
        "fi",
        "trap - EXIT",
        "release_evidence_cleanup",
        *(
            ('rm -f -- "$release_revision_file"',)
            if source_revision_file is not None
            else ()
        ),
    )


def render_release_wrapper(
    *,
    prefix: Path,
    state_path: Path,
    compose: Path,
    compose_wrapper: Path | None,
    build_services: Sequence[str],
    build_image_specs: Mapping[str, tuple[str, str]] | None = None,
    preamble: str = "",
    source_revision: str | None,
    runtime_snapshot: Path,
    install_uuid: str,
    release_images: Sequence[str],
    install_name: str = "",
    project: str | None = None,
    runtime_uid: int | None = None,
    build_progress: bool = False,
    cleanup_images: bool = False,
) -> str:
    """Render the explicit first-release command for a scoped installation."""

    roles = tuple(
        image.split("/", 1)[1].split(":", 1)[0] for image in release_images
    )
    return render_update_wrapper(
        prefix=prefix,
        state_path=state_path,
        compose=compose,
        compose_wrapper=compose_wrapper,
        build_services=build_services,
        build_image_specs=build_image_specs,
        preamble=preamble,
        runtime_uid=runtime_uid,
        install_uuid=install_uuid,
        install_name=install_name,
        project=project,
        runtime_snapshot=runtime_snapshot,
        source_revision=source_revision,
        publish_roles=roles,
        fetch_source=False,
        build_progress=build_progress,
        cleanup_images=cleanup_images,
    )


__all__ = [
    "render_release_wrapper",
    "render_update_wrapper",
]
