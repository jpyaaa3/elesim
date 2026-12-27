"""Generate a host-preserving Docker Compose installation for EleSim roles."""

from __future__ import annotations

import hashlib
import json
import os
import pwd
import re
import secrets
import shlex
import shutil
import stat
import tempfile
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Callable, Mapping, Sequence

import yaml

from .capabilities import detect_install_gpu_devices, detect_install_wslg, detect_jetson_l4t
from .configuration import (
    bind_installed_data_paths,
    copy_app_config_tree,
    dds_enclave,
    generate_role_configs,
    app_keystore_path,
    app_directory,
)
from .credentials import _resolve_non_symlink_path, validate_external_turn_credentials
from .developer import (
    developer_service,
    developer_wrapper,
    resolve_developer_username,
    validate_developer_workspace,
    write_developer_context,
)
from .manager_lifecycle import (
    compose_owner_guard,
    host_helper_fragment,
    manager_lifecycle_fragment,
)
from .install_transaction import FreshInstallRollback, RefreshControlRollback, installation_lock
from .instance_identity import (
    CONTAINER_NAMING_HASH,
    CONTAINER_NAMING_SYSTEM,
    container_name as scoped_container_name,
    installation_container_name,
    image_reference,
    project_name,
    system_container_name,
    validate_container_naming,
)
from .readable_names import (
    random_install_name,
    reserve_image_name,
    reserve_name,
    role_build_identity,
    role_release_names,
    reserve_role_release_name,
)
from .ownership import (
    DOCKER_BUILD_FINGERPRINT_LABEL,
    DOCKER_INSTALL_UUID_LABEL,
    DockerOwnership,
    HostUninstallerBundle,
    OwnershipManifest,
    OwnershipRefresh,
    install_host_uninstaller_bundle,
    ownership_install_uuid,
    prepare_ownership_refresh,
    write_ownership_manifest,
)
from .security_provisioning import (
    launch_guard,
    provisioning_required_path,
    sync_provisioning_required,
)
from .security_views import prepare_app_keystore_views
from .runtime_status import render_compose_status_wrapper, render_gpu_probe
from .shell import operator_home, render_operator_wrapper, write_executable
from .state import (
    ComputeSettings,
    ContainerNetworkSettings,
    InstallState,
    docker_build_compute_mode,
)
from .uninstall import UninstallSafetyError, validate_docker_ownership
from .source_retention import register_reference
from .build_cache import wrapper as build_cache_wrapper
from .build_resources import BuildResources, detect_build_resources
from .updater import render_compose_build_progress, render_release_wrapper, render_update_wrapper
from .releases import list_releases, runtime_data_digest


@dataclass(frozen=True)
class ContainerAction:
    title: str
    detail: str


GENERAL_COMPOSE_PROJECT = "elesim-runtime"
# Scoped connection-manager wrappers need a stable host endpoint for each
# install/system pair.  Keep it in a high, non-privileged application range;
# the legacy (unscoped) wrapper intentionally remains on port 8766.
SCOPED_MANAGER_PORT_BASE = 49152
SCOPED_MANAGER_PORT_SPAN = 16384
ROLE_CONTAINER_NAMES = {
    "pilot": "elesim-pilot",
    "ui": "elesim-ui",
    "sim": "elesim-sim",
}
# These are Docker container names, not host-side operator commands.  Role
# lifecycle is intentionally exposed through ``elesim-up <role>`` so the bin
# directory does not accumulate one wrapper per application.
CONTAINER_ROLE_WRAPPER_NAMES = tuple(
    f"elesim-{role}" for role in ROLE_CONTAINER_NAMES
)
# Detect containers created by the immediately preceding naming scheme so a
# second installation cannot leave an old role process running beside the new
# fixed name.
# Names emitted by the pre-pilot/sim installer.  They are only inspected during
# cleanup so an upgrade cannot leave an old process running beside the new one.
LEGACY_ROLE_CONTAINER_NAMES = ("elesim-controller", "elesim-simulator")
DOCKER_LOGGING = {
    "driver": "json-file",
    "options": {"max-size": "10m", "max-file": "4"},
}
RUNTIME_LOG_RETENTION = 5
# Tailscale recommends the rolling ``stable`` tag for immutable containers.
# ``elesim-tailscale update`` explicitly pulls and recreates this sidecar, so
# normal runtime restarts remain deterministic while an operator-requested
# update advances to the current stable client.
TAILSCALE_IMAGE = "tailscale/tailscale:stable"
TAILSCALE_CONTAINER_NAME = "elesim-tailscale"
_SOURCE_REVISION = re.compile(r"(?:git-[0-9a-f]{40}|sha256-[0-9a-f]{64})\Z")
_RELEASE_IMAGE_ROLES = frozenset(("pilot", "sim", "ui"))


def _build_context_fingerprint(
    context: Path,
    *,
    build_args: Mapping[str, str] | None = None,
) -> str:
    """Hash the generated Docker inputs and the arguments that affect them.

    Docker's normal build cache is deliberately left to BuildKit.  This
    digest is only a cheap, explicit ownership/version marker for the host
    launcher, so it must ignore mtimes and absolute paths while retaining
    file contents, executable bits, relative names and build arguments.
    Generated contexts must not contain symlinks; rejecting one here keeps the
    marker from silently describing a different target than Docker receives.
    """

    if context.is_symlink() or not context.is_dir():
        raise ValueError(f"image context must be a real directory: {context}")
    digest = hashlib.sha256()
    entries = sorted(
        context.rglob("*"),
        key=lambda path: path.relative_to(context).as_posix(),
    )
    for entry in entries:
        relative = entry.relative_to(context).as_posix()
        metadata = entry.lstat()
        if stat.S_ISLNK(metadata.st_mode):
            raise ValueError(f"symlinks are not allowed below image context: {entry}")
        if stat.S_ISDIR(metadata.st_mode):
            kind = "directory"
        elif stat.S_ISREG(metadata.st_mode):
            kind = "file"
        else:
            raise ValueError(f"image context contains an unsupported entry: {entry}")
        digest.update(kind.encode("ascii"))
        digest.update(b"\0")
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(f"{stat.S_IMODE(metadata.st_mode):o}".encode("ascii"))
        digest.update(b"\0")
        if kind == "file":
            digest.update(str(metadata.st_size).encode("ascii"))
            digest.update(b"\0")
            with entry.open("rb") as handle:
                while chunk := handle.read(1024 * 1024):
                    digest.update(chunk)
            digest.update(b"\0")
    for key, value in sorted(
        (str(key), str(value)) for key, value in (build_args or {}).items()
    ):
        digest.update(b"build-arg\0")
        digest.update(key.encode("utf-8"))
        digest.update(b"\0")
        digest.update(value.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def _resolve_viewer_user() -> str:
    """Return the host account used for opt-in X11 Viewer access.

    The setup package normally runs in a disposable container as the calling
    UID/GID.  That container intentionally does not mount the host
    ``/etc/passwd``, so ``pwd.getpwuid`` is not a reliable primary lookup
    there.  Bootstrap passes the host account explicitly; direct invocations
    still have the usual shell variables available.  Keep the passwd lookup
    only as a compatibility fallback and never let a missing passwd entry
    abort an otherwise valid installation.
    """

    for variable in ("ELESIM_HOST_USER", "USER", "LOGNAME"):
        value = os.environ.get(variable, "").strip()
        if value:
            return value
    try:
        return pwd.getpwuid(os.getuid()).pw_name
    except KeyError:
        # The supported bootstrap path always supplies ELESIM_HOST_USER.  A
        # numeric fallback keeps direct/minimal environments installable; an
        # explicit Viewer launch can then report an X11 ACL error if that
        # environment cannot resolve the account name.
        return str(os.getuid())


def _read_generated_compose(compose_path: Path) -> dict:
    if compose_path.is_symlink() or not compose_path.is_file():
        raise ValueError(f"Compose manifest is not a regular file: {compose_path}")
    try:
        payload = yaml.safe_load(compose_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f"Compose manifest could not be read: {compose_path}") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("services"), dict):
        raise ValueError(f"Compose manifest has no services object: {compose_path}")

    return payload


def refresh_compose_dds_environment(state: InstallState) -> None:
    """Refresh generated Compose DDS variables after ``elesim-net configure``.

    The network configurator owns the installed state and role XML, while the
    Compose file is generated during installation.  Updating only the former
    leaves stale ``ELESIM_DDS_*`` values behind (notably after switching from
    a direct ``tailscale*`` attempt to a routed ``eth0``/static-peer setup).
    Keep the generated manifest self-consistent without rebuilding images or
    touching running containers; the next lifecycle start will read it.
    """

    if state.install_mode != "container":
        return
    compose_path = state.prefix_path / "containers" / "compose.yaml"
    # ``Path.exists`` is false for a broken symlink.  Treat that as a
    # corrupted generated reference rather than silently skipping the
    # refresh and leaving DDS values stale.
    if not os.path.lexists(compose_path):
        return
    payload = _read_generated_compose(compose_path)
    services = payload["services"]
    installer = ContainerInstaller(state)
    for role in state.runtime_roles:
        service = services.get(role)
        if not isinstance(service, dict) or not isinstance(service.get("environment"), dict):
            raise ValueError(f"Compose service {role!r} has no environment object")
        service["environment"].update(installer._dds_environment(role))
    for service_name in ("tools", "runtime-tools"):
        tools = services.get(service_name)
        if isinstance(tools, dict) and isinstance(tools.get("environment"), dict):
            tools["environment"].update(
                installer._dds_environment(state.runtime_roles[0], enclave_override=True)
            )
            # The doctor borrows an assigned role identity and its XML. A
            # topology can stop using the first role in the installed inventory.
            selected = state.runtime_roles[0]
            replacements = {}
            for role in state.roles:
                root = app_directory(state, role) / "config"
                selected_root = app_directory(state, selected) / "config"
                replacements[f"{root}/cyclonedds.xml:/opt/elesim/config/cyclonedds.xml:ro"] = (
                    f"{selected_root}/cyclonedds.xml:/opt/elesim/config/cyclonedds.xml:ro"
                )
                replacements[f"{root}:{root}:ro"] = f"{selected_root}:{selected_root}:ro"
                key = app_keystore_path(state, role)
                selected_key = app_keystore_path(state, selected)
                replacements[f"{key}:{key}:ro"] = f"{selected_key}:{selected_key}:ro"
            tools["volumes"] = [replacements.get(volume, volume) for volume in tools.get("volumes", [])]

    rendered = yaml.safe_dump(payload, sort_keys=False, allow_unicode=True)
    mode = stat.S_IMODE(compose_path.stat().st_mode)
    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        dir=compose_path.parent,
        prefix=f".{compose_path.name}.",
        delete=False,
    ) as handle:
        handle.write(rendered)
        temporary = Path(handle.name)
    try:
        temporary.chmod(mode)
        os.replace(temporary, compose_path)
    finally:
        if temporary.exists():
            temporary.unlink()


def build_container_plan(state: InstallState) -> tuple[ContainerAction, ...]:
    state.validate()
    root = state.prefix_path / "containers"
    actions = [
        ContainerAction("Host", "Existing Python/APT environment is unchanged"),
        ContainerAction(
            "Compose",
            f"{state.container_network.mode} project: {root / 'compose.yaml'}",
        ),
    ]
    # ``containers/build`` is the historical location. A previous
    # privileged run can leave it unreadable, in which case the installer
    # deliberately switches to ``.runtime-build``. Describe both locations
    # so the plan never claims that the legacy path is guaranteed to be used.
    context_detail = (
        f"Isolated image context: {root / 'build' / '{role}'} "
        f"(falls back to {root / '.runtime-build' / '{role}'} if unwritable)"
    )
    actions.extend(
        ContainerAction(role, context_detail.format(role=role))
        for role in state.roles
    )
    if state.developer_attachment.enabled:
        actions.append(
            ContainerAction(
                "Developer tools",
                "Optional developer profile in the current installation namespace",
            )
        )
    actions.extend(
        (
            ContainerAction("Tools", "Dedicated elesim-setup/elesim-net tools image"),
            ContainerAction("Commands", f"Compose execution wrappers: {state.bin_path}"),
            ContainerAction("Next", f"Configure hosts and roles: {state.bin_path / 'elesim-connections'}"),
        )
    )
    return tuple(actions)


class ContainerInstaller:
    _ROS_BASE_IMAGE = "ros:humble-ros-base-jammy"

    def __init__(
        self,
        state: InstallState,
        *,
        state_path: Path | None = None,
        shell_bashrc: Path | None = None,
        dry_run: bool = False,
        log: Callable[[str], None] = print,
        on_commit: Callable[[], None] | None = None,
    ) -> None:
        self.state = state.validate().with_legacy_ui_policy()
        if self.state.install_mode != "container":
            raise ValueError("ContainerInstaller requires install_mode=container")
        self.state_path = (
            self.state.state_path
            if state_path is None
            else state_path.expanduser().resolve()
        )
        self.dry_run = bool(dry_run)
        self.log = log
        self.on_commit = on_commit
        self._install_uuid = ""
        self._install_name = ""
        # Direct helper calls retain the historical literals for compatibility
        # with setup-unit callers.  ``run`` selects the install namespace after
        # ownership has been validated, before any generated artifact exists.
        self._scoped_namespace = False
        # Set before ownership preflight. A valid legacy manifest deliberately
        # does not claim the immutable-instance roots; a new/unknown prefix
        # does claim them so stale trees fail closed.
        self._claim_scoped_roots = True
        self._compose_project = GENERAL_COMPOSE_PROJECT
        self._container_naming = CONTAINER_NAMING_HASH
        self._role_container_names = dict(ROLE_CONTAINER_NAMES)
        self._special_container_names = {
            "tailscale": TAILSCALE_CONTAINER_NAME,
            "coturn": "elesim-coturn",
            "manager": "elesim-manager",
            "dev": "elesim-dev",
        }
        self._image_fingerprints: dict[str, str] = {}
        # Each application role owns an independent readable release alias.
        # Tools/developer images retain their own build aliases because they
        # are infrastructure, not release roles.
        self._release_aliases: dict[str, str] = {}
        self.shell_bashrc = (
            None
            if shell_bashrc is None
            else Path(os.path.abspath(os.fspath(shell_bashrc.expanduser())))
        )
        # Prefer the public install cache, but retain a private migration
        # location for installations whose old root-owned cache cannot be
        # chmod-ed by the current operator.
        self._runtime_cache_root = self.state.prefix_path / "cache"
        # Image contexts are generated data, not a source checkout.  Keep a
        # private fallback alongside the legacy ``containers/build`` tree so
        # an interrupted/root-owned previous install cannot make update fail
        # before Compose is regenerated.
        self._build_root = self.container_root / "build"

    @property
    def container_root(self) -> Path:
        return self.state.prefix_path / "containers"

    def run(self) -> None:
        if self.dry_run:
            self._run_locked()
            return
        with installation_lock(self.state.prefix_path, self.state.bin_path):
            self._run_locked()

    def _run_locked(self) -> None:
        if not self.dry_run:
            register_reference(self.state.source_path, self.state_path)
            if self.state.developer_attachment.workspace_path is not None:
                register_reference(self.state.developer_attachment.workspace_path, self.state_path)
        self._validate_source()
        if self.state.developer_attachment.workspace_path is not None:
            validate_developer_workspace(
                self.state.developer_attachment.workspace_path
            )
        self.state.require_installable_dds()
        self._validate_external_turn_credentials()
        self._claim_scoped_roots = self._should_claim_scoped_roots()
        ownership_refresh = prepare_ownership_refresh(
            prefix=self.state.prefix_path,
            bin_dir=self.state.bin_path,
            edition="general",
            claimed_paths=self._claimed_paths(),
        )
        self._install_uuid = ownership_install_uuid(ownership_refresh)
        self._select_docker_namespace(ownership_refresh)
        self._validate_legacy_docker_adoption(ownership_refresh)
        prefix_created = not os.path.lexists(self.state.prefix_path)
        bin_created = not os.path.lexists(self.state.bin_path)
        self.log("\nContainer installation plan")
        for action in build_container_plan(self.state):
            self.log(f"  [{action.title}] {action.detail}")
        self.log("")
        if self.dry_run:
            self.log("[DRY-RUN] The host and Docker daemon were not changed.")
            return

        from .capabilities import require_payload_space
        require_payload_space(self.state.prefix_path, self.state.source_path / "payload", purpose="installation/update and backup")
        if ownership_refresh is None:
            transaction = FreshInstallRollback(
                prefix=self.state.prefix_path, bin_dir=self.state.bin_path,
                generated_paths=(*self._claimed_paths(), self.state.prefix_path / "install-ownership.json"),
                enabled=True,
            )
        else:
            transaction = RefreshControlRollback(
                manifest=Path(ownership_refresh.manifest_path),
                paths=(
                    self.state_path, self.container_root / "compose.yaml",
                    *self._wrapper_paths(include_uninstaller=True),
                    *(Path(wrapper.path) for wrapper in ownership_refresh.wrappers),
                    *(
                        Path(entry.path) for entry in ownership_refresh.owned_paths
                        if entry.kind == "file"
                        and Path(entry.path).is_relative_to(self.state.prefix_path / "apps")
                    ),
                ),
            )
        with transaction:
            # Retire only the exact old wrapper owned by this installation.
            # RefreshControlRollback retains it if the update later fails.
            retired_names = ["elesim-instance-register"]
            if self._scoped_namespace:
                retired_names.extend(("elesim-up", "elesim-down"))
            for retired_name in retired_names:
                retired_register = self.state.bin_path / retired_name
                if ownership_refresh is None or not os.path.lexists(retired_register):
                    continue
                recorded = next((w for w in ownership_refresh.wrappers
                                 if Path(w.path) == retired_register), None)
                if recorded is None:
                    self.log(f"[ownership] Preserving unrecorded retired wrapper: {retired_register}")
                    continue
                if (retired_register.is_symlink()
                        or not retired_register.is_file()
                        or hashlib.sha256(retired_register.read_bytes()).hexdigest() != recorded.sha256):
                    raise ValueError("retired wrapper is not unchanged install-owned content")
                retired_register.unlink()
            self.log("[1/6] Preparing installation directory and runtime data")
            self._image_fingerprints.clear()
            self._release_aliases.clear()
            self.state.prefix_path.mkdir(parents=True, exist_ok=True)
            self.state.bin_path.mkdir(parents=True, exist_ok=True)
            self._reserve_install_name()
            # Fresh installs choose their human-readable Compose namespace after
            # the reservation is durable. Refreshes retain the prior project.
            self._select_docker_namespace(ownership_refresh)
            self._prepare_manager_roots()
            self._prepare_scoped_roots()
            self._runtime_cache_root = self._prepare_runtime_cache()
            self._build_root = self._prepare_build_root()
            prepare_app_keystore_views(self.state)
            if self.state.dds.managed_security_pending:
                sync_provisioning_required(self.state)
            self._prepare_tailscale_state()
            self._prepare_turn_secret()
            self._copy_runtime_data()
            if self._scoped_namespace:
                self._copy_runtime_snapshot()
            generate_role_configs(self.state)
            self.log("[2/6] Creating role image contexts")
            for role in self.state.roles:
                self._write_role_context(role)
            self._select_release_aliases()
            for role in self.state.roles:
                self._register_role_image_reference(role)
            if self.state.developer_attachment.enabled:
                self._write_developer_context()
            self.log("[3/6] Creating installation and diagnostic tools context")
            self._write_tools_context()
            self.log("[4/6] Creating Compose configuration")
            self._write_compose()
            self.log("[5/6] Creating runtime commands")
            self._write_wrappers(ownership_refresh)
            self.log("[6/6] Saving installation state and uninstall ownership")
            saved = self.state.save(self.state_path)
            if not self.state.dds.managed_security_pending:
                sync_provisioning_required(self.state)
            bundle = install_host_uninstaller_bundle(
                prefix=self.state.prefix_path,
                bin_dir=self.state.bin_path,
            )
            # Keep bin/elesim as the single integrity-checked executable.
            # Never adopt an operator-created shortcut, even if it points there.
            shortcut = self.state.prefix_path / "elesim"
            created_link = None
            if self.state.bin_path == self.state.prefix_path / "bin":
                try:
                    shortcut.symlink_to("bin/elesim")
                except FileExistsError:
                    pass
                else:
                    created_link = shortcut.lstat()
            try:
                manifest = self._write_ownership_manifest(
                    bundle=bundle,
                    refresh=ownership_refresh,
                    prefix_created=prefix_created,
                    bin_created=bin_created,
                    shortcut=shortcut if created_link is not None else None,
                )
                transaction.commit()
            except BaseException:
                if (created_link is not None and shortcut.is_symlink()
                        and os.path.samestat(created_link, shortcut.lstat())):
                    shortcut.unlink()
                raise
            if self.on_commit is not None:
                self.on_commit()
        self.log(f"[Complete] Installation state: {saved}")
        self.log(f"[Complete] Uninstall ownership: {manifest.path}")
        if self._scoped_namespace:
            self.log(
                "[Next] Register a release instance, then run by system: "
                f"{self.state.bin_path / 'elesim-instance'} <system> <up|down|logs|status|remove>"
            )
        else:
            self.log(f"[Next] Build and start images: {self.state.bin_path / 'elesim-up'}")

    def _select_docker_namespace(self, refresh: OwnershipRefresh | None) -> None:
        """Select the immutable Docker boundary for this install refresh.

        A manifest is the compatibility boundary: a missing manifest means a
        new scoped install, the historical project remains exactly historical,
        and any other project is foreign rather than something to adopt.
        """

        previous = None if refresh is None else refresh.docker
        if previous is not None and previous.install_name:
            self._install_name = previous.install_name
        if refresh is not None and previous is None:
            raise ValueError(
                "existing container installation ownership has no Docker namespace"
            )
        allowed_projects = {
            GENERAL_COMPOSE_PROJECT,
            project_name(self._install_uuid),
        }
        if previous is not None and previous.install_name:
            allowed_projects.add(
                project_name(self._install_uuid, install_name=previous.install_name)
            )
        if previous is not None and previous.project not in allowed_projects:
            raise ValueError(
                "existing Docker project is not the current EleSim namespace: "
                f"{previous.project}"
            )
        self._scoped_namespace = refresh is None or (
            previous is not None and previous.project != GENERAL_COMPOSE_PROJECT
        )
        self._container_naming = (
            CONTAINER_NAMING_HASH
            if not self._scoped_namespace
            else (
                CONTAINER_NAMING_SYSTEM
                if previous is None
                else validate_container_naming(previous.container_naming)
            )
        )
        # Keep the existing project literal on refresh.  A project rename
        # would orphan running instances; readable names are an image/release
        # identity upgrade and are therefore adopted without changing the
        # established Compose boundary.
        self._compose_project = (
            previous.project
            if previous is not None and self._scoped_namespace
            else (
                project_name(self._install_uuid, install_name=self._install_name)
                if self._scoped_namespace
                else GENERAL_COMPOSE_PROJECT
            )
        )
        if self._scoped_namespace:
            self._role_container_names = {
                role: (
                    installation_container_name(self._install_name, role)
                    if self._container_naming == CONTAINER_NAMING_SYSTEM
                    and self._install_name
                    else scoped_container_name(self._install_uuid, role)
                )
                for role in ROLE_CONTAINER_NAMES
            }
            self._special_container_names = {
                key: (
                    installation_container_name(self._install_name, key)
                    if self._container_naming == CONTAINER_NAMING_SYSTEM
                    and self._install_name
                    else scoped_container_name(self._install_uuid, key)
                )
                for key in self._special_container_names
            }

    def _container_name(self, role: str) -> str:
        return self._role_container_names[role]

    def _reserve_install_name(self) -> None:
        """Persist the short install name before any generated tag is used.

        The per-user registry is the normal location.  A sibling registry is
        a safe fallback for locked-down homes (and for the bootstrap's
        temporary test prefix); it still serializes all installs sharing the
        same installation parent without requiring Docker access.
        """

        if not self._scoped_namespace:
            return
        candidates = []
        try:
            home = self.shell_bashrc.parent if self.shell_bashrc else operator_home()
            candidates.append(home / ".local/share/elesim/names.json")
        except (OSError, ValueError):
            pass
        candidates.append(self.state.prefix_path.parent / ".elesim-names.json")
        last_error: OSError | None = None
        for registry in candidates:
            try:
                parent = registry.parent
                if parent.exists() and not os.access(parent, os.W_OK):
                    continue
                reserved = reserve_name(
                    registry,
                    "installs",
                    self._install_uuid,
                    generate=(lambda: self._install_name) if self._install_name else random_install_name,
                )
                if self._install_name and reserved != self._install_name:
                    raise ValueError("installation name reservation changed")
                self._install_name = reserved
                return
            except OSError as exc:
                last_error = exc
        if last_error is not None:
            raise ValueError("cannot persist the readable installation name") from last_error
        raise ValueError("no writable readable-name registry is available")

    def _infra_container_name(self, key: str) -> str:
        return self._special_container_names[key]

    def _select_release_aliases(
        self, *, source_revision: str | None = None, snapshot: Path | None = None,
    ) -> None:
        """Reserve role-specific readable suffixes for scoped release inputs.

        Selection happens only after every role context and the immutable
        runtime snapshot have been fingerprinted.  Docker can therefore reuse
        unchanged layers while each application role gets its own short tag.
        Missing source metadata remains the compatibility path for direct
        legacy helpers.
        """

        if not self._scoped_namespace or not self._install_name:
            return
        if source_revision is None:
            source_revision = os.environ.get("ELESIM_SOURCE_REVISION", "").strip()
        if not source_revision:
            if os.environ.get("ELESIM_SCOPED_UPDATE") == "1":
                raise ValueError("scoped update requires authenticated source revision")
            return
        if _SOURCE_REVISION.fullmatch(source_revision) is None:
            raise ValueError("invalid authenticated source revision")
        if snapshot is None:
            snapshot = self.container_root / "runtime-snapshot"
        try:
            runtime_digest = runtime_data_digest(snapshot)
        except (OSError, ValueError) as exc:
            raise ValueError("runtime snapshot digest could not be computed") from exc
        roles = tuple(self.state.roles)
        if not roles or not set(roles) <= _RELEASE_IMAGE_ROLES:
            raise ValueError("invalid scoped release roles")
        registry = self.container_root / "image-names.json"
        previous = list_releases(self.state.prefix_path, install_uuid=self._install_uuid)
        compose = self.container_root / "compose.yaml"
        services = _read_generated_compose(compose)["services"] if previous and compose.exists() else {}
        for role in roles:
            # Old installations can have several aliases for the same build.
            # Prefer the installed Compose tag among verified release records.
            installed = services.get(role, {}).get("image")
            ordered = sorted(previous, key=lambda release: release.role_images.get(role) != installed)
            self._release_aliases[role] = reserve_role_release_name(
                registry,
                source_revision,
                role,
                self._image_fingerprints[role],
                runtime_digest,
                previous_inputs=(
                    (release.source_revision, release.runtime_data_digest)
                    for release in ordered
                    if release.build_fingerprints.get(role) == self._image_fingerprints[role]
                ),
            )

    def _register_role_image_reference(self, role: str) -> None:
        """Record the selected role tag so Compose label generation can use it."""

        self._image_fingerprints[self._image_name(role)] = self._image_fingerprints[role]

    def _image_name(self, role: str) -> str:
        if not self._scoped_namespace:
            return f"elesim/{role}:local"
        try:
            fingerprint = self._image_fingerprints[role]
        except KeyError as exc:
            raise RuntimeError(
                f"image context fingerprint is unavailable: {role}"
            ) from exc
        if not self._install_name:
            return image_reference(self._install_uuid, role, fingerprint)
        release_alias = self._release_aliases.get(role, "")
        if not release_alias and role in _RELEASE_IMAGE_ROLES:
            names = role_release_names(
                self.container_root / "image-names.json", role_build_identity(role, fingerprint)
            )
            release_alias = next(iter(names), "")
        if release_alias and role in _RELEASE_IMAGE_ROLES:
            return image_reference(
                self._install_uuid,
                role,
                fingerprint,
                install_name=self._install_name,
                image_name=release_alias,
            )
        version = reserve_image_name(
            self.container_root / "image-names.json", role, fingerprint,
        )
        return image_reference(self._install_uuid, role, fingerprint,
                               install_name=self._install_name, image_name=version)

    def _claimed_paths(self) -> tuple[Path, ...]:
        claims = [
            self.container_root,
            self.state.prefix_path / "apps",
            self.state.prefix_path / "data",
            self.state.prefix_path / "cache",
            self.state.prefix_path / ".runtime-cache",
            self.state.prefix_path / "connections",
            self.state.prefix_path / "security",
            self.state.prefix_path / "secrets",
            *(
                (
                    # Scoped installs retain immutable releases and endpoint
                    # instances across refreshes. Claim these exact roots
                    # during preflight so an unowned stale tree is never
                    # silently adopted by a new install.
                    self.state.prefix_path / "releases",
                    self.state.prefix_path / "instances",
                    self.state.prefix_path / "maintenance",
                )
                if self._claim_scoped_roots
                else ()
            ),
            # A prior General install may have emitted one wrapper per role.
            # Keep those paths in the preflight claims so an orphaned wrapper
            # without a manifest fails closed instead of being silently
            # adopted by the consolidated ``elesim-up`` surface.
            *(self.state.bin_path / name for name in CONTAINER_ROLE_WRAPPER_NAMES),
            *(
                tuple(self.state.bin_path / name for name in ("elesim-instance", "elesim-register"))
                if self._claim_scoped_roots
                else ()
            ),
            self.state.bin_path / "elesim-release",
            *self._wrapper_paths(include_uninstaller=True),
        ]
        if _is_within(self.state_path, self.state.prefix_path):
            claims.append(self.state_path)
        return tuple(claims)

    def _should_claim_scoped_roots(self) -> bool:
        """Keep legacy refreshes outside the immutable-instance boundary."""

        manifest_path = self.state.prefix_path / "install-ownership.json"
        if not os.path.lexists(manifest_path):
            return True
        try:
            previous = OwnershipManifest.load(manifest_path)
        except Exception:
            # The ownership preflight below owns the precise corruption
            # diagnostic. Keep the conservative claim until then.
            return True
        docker = previous.docker
        return docker is None or docker.project != GENERAL_COMPOSE_PROJECT

    def _write_ownership_manifest(
        self,
        *,
        bundle: HostUninstallerBundle,
        refresh: OwnershipRefresh | None,
        prefix_created: bool,
        bin_created: bool,
        shortcut: Path | None = None,
    ) -> OwnershipManifest:
        wrappers = self._wrapper_paths(include_uninstaller=True)
        inventory_roots: list[Path] = [
            self.container_root,
            self.state.prefix_path / "apps",
            self.state.prefix_path / "data",
            bundle.root,
        ]
        if shortcut is not None:
            inventory_roots.append(shortcut)
        external_paths: list[Path] = []
        if _is_within(self.state_path, self.state.prefix_path):
            inventory_roots.append(self.state_path)
        else:
            external_paths.append(self.state_path)
            self.log(
                "[ownership] Preserving custom state file outside the prefix: "
                f"{self.state_path}"
            )
        if (
            self.state.dds.security_profile == "sros2"
            and self.state.dds.security_provisioning == "external"
            and self.state.dds.keystore_path is not None
        ):
            external_paths.append(self.state.dds.keystore_path)
        if self.state.turn.mode == "external" and self.state.turn.credential_path is not None:
            external_paths.append(self.state.turn.credential_path)
        containers = tuple(self._container_name(role) for role in self.state.roles)
        if self.state.container_network.uses_tailscale_sidecar:
            containers = (*containers, self._infra_container_name("tailscale"))
        if self.state.turn.managed:
            containers = (*containers, self._infra_container_name("coturn"))
        if self.state.developer_attachment.enabled:
            containers = (*containers, self._infra_container_name("dev"))
        # Legacy keeps its historical fixed manager ownership.  Scoped
        # managers are per-system transient names and register themselves
        # atomically from the host wrapper immediately before creation.
        if not self._scoped_namespace:
            containers = (*containers, self._infra_container_name("manager"))
        docker = DockerOwnership(
            install_uuid=self._install_uuid,
            compose_file=str(self.container_root / "compose.yaml"),
            project=self._compose_project,
            containers=containers,
            local_images=(
                *(self._image_name(role) for role in self.state.roles),
                self._image_name("tools"),
                *((self._image_name("dev"),) if self.state.developer_attachment.enabled else ()),
            ),
            context=self.state.container_network.docker_context,
            engine_id=self.state.container_network.docker_engine_id,
            install_name=self._install_name,
            container_naming=self._container_naming,
        )
        created_roots = tuple(
            path
            for path, created in (
                (self.state.prefix_path, prefix_created),
                (self.state.bin_path, bin_created),
            )
            if created
        )
        return write_ownership_manifest(
            prefix=self.state.prefix_path,
            bin_dir=self.state.bin_path,
            edition="general",
            inventory_roots=inventory_roots,
            managed_roots=(
                self.container_root,
                self.state.prefix_path / "apps",
                self.state.prefix_path / "data",
                self.state.prefix_path / "cache",
                self.state.prefix_path / ".runtime-cache",
                self.state.prefix_path / "connections",
                self.state.prefix_path / "security",
                self.state.prefix_path / "secrets",
                *(
                    (
                        self.state.prefix_path / "releases",
                        self.state.prefix_path / "instances",
                        self.state.prefix_path / "maintenance",
                    )
                    if self._scoped_namespace
                    else ()
                ),
            ),
            created_roots=created_roots,
            wrapper_paths=wrappers,
            log_roots=(self.state.prefix_path / "logs",),
            authority_roots=(self.state.prefix_path / "authority",),
            external_paths=external_paths,
            shell_bashrc=self.shell_bashrc,
            docker=docker,
            install_uuid=self._install_uuid,
            refresh=refresh,
        )

    def _validate_legacy_docker_adoption(
        self,
        refresh: OwnershipRefresh | None,
    ) -> None:
        """Fail closed before pinning an unpinned legacy install to a daemon."""

        previous = None if refresh is None else refresh.docker
        settings = self.state.container_network
        if (
            previous is None
            or previous.context
            or previous.engine_id
            or not settings.docker_context
            or not settings.docker_engine_id
        ):
            return
        candidate = DockerOwnership(
            install_uuid=previous.install_uuid,
            compose_file=previous.compose_file,
            project=previous.project,
            containers=previous.containers,
            local_images=previous.local_images,
            context=settings.docker_context,
            engine_id=settings.docker_engine_id,
            install_name=previous.install_name,
            container_naming=previous.container_naming,
        )
        try:
            containers, images = validate_docker_ownership(candidate)
        except UninstallSafetyError as exc:
            raise ValueError(
                "The existing unpinned EleSim installation cannot be safely "
                f"attached to the current Docker daemon: {exc}"
            ) from exc
        if containers or images:
            return
        raise ValueError(
            "There is no evidence that the existing unpinned EleSim installation "
            "belongs to the current Docker daemon. At least one existing container "
            "or image with matching manifest labels and a Compose boundary is "
            "required. A legacy installation that has never been built cannot be "
            "updated automatically. Rerun it with the existing Docker context, or "
            "verify ownership and perform a clean uninstall/reinstall."
        )

    def _prepare_manager_roots(self) -> None:
        """Create only the private roots mounted writable into the manager."""

        for name in ("connections", "authority", "security", "secrets"):
            path = self.state.prefix_path / name
            if os.path.lexists(path):
                metadata = os.lstat(path)
                if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISDIR(
                    metadata.st_mode
                ):
                    raise ValueError(
                        f"manager data root must be a real directory: {path}"
                    )
            else:
                path.mkdir(mode=0o700)
            try:
                directory_fd = os.open(
                    path,
                    os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                )
            except OSError as exc:
                raise ValueError(
                    f"cannot safely open manager data root: {path}"
                ) from exc
            try:
                try:
                    os.fchmod(directory_fd, 0o700)
                except OSError as exc:
                    raise PermissionError(
                    f"cannot set manager data root permissions: {path}"
                    ) from exc
            finally:
                os.close(directory_fd)

    def _prepare_scoped_roots(self) -> None:
        """Create immutable-release/instance roots for a scoped install.

        These roots are deliberately not touched on refresh.  Existing
        releases and systems are user data owned by the scoped installation,
        not generated Compose output.
        """

        if not self._scoped_namespace:
            return
        for name in ("releases", "instances", "maintenance"):
            path = self.state.prefix_path / name
            if os.path.lexists(path):
                metadata = os.lstat(path)
                if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISDIR(metadata.st_mode):
                    raise ValueError(f"scoped state root must be a real directory: {path}")
            else:
                path.mkdir(mode=0o700)
            path.chmod(0o700)

            if name == "releases":
                lock_path = path / ".publish.lock"
                fd = os.open(
                    lock_path,
                    os.O_CREAT
                    | os.O_RDWR
                    | os.O_NOFOLLOW
                    | os.O_CLOEXEC,
                    0o600,
                )
                try:
                    info = os.fstat(fd)
                    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                        raise ValueError(
                            "release publication lock must be a singly-linked regular file"
                        )
                finally:
                    os.close(fd)

    def _prepare_runtime_cache(self) -> Path:
        """Prepare a user-owned cache, tolerating legacy root-owned state.

        Older general installs ran Sim as root and could leave
        ``cache/genesis`` inaccessible to the normal installer user. Never
        delete or adopt that data: fall back to a fresh, exact EleSim-owned
        cache subtree under the same prefix and keep the legacy cache intact.
        """

        legacy = self.state.prefix_path / "cache"
        fallback = self.state.prefix_path / ".runtime-cache"
        for candidate in (legacy, fallback):
            if candidate.is_symlink():
                raise ValueError(f"runtime cache must not be a symlink: {candidate}")
        # Once migration selected the fallback, keep using it even if an
        # administrator later repairs the legacy directory. This avoids
        # silently switching away from a warm cache on the next update.
        candidates = (fallback, legacy) if fallback.exists() else (legacy, fallback)
        for index, cache_root in enumerate(candidates):
            try:
                for cache_path in (cache_root, cache_root / "genesis"):
                    if cache_path.is_symlink():
                        raise ValueError(
                            f"runtime cache must not be a symlink: {cache_path}"
                        )
                    cache_path.mkdir(mode=0o700, parents=True, exist_ok=True)
                    cache_path.chmod(0o700)
                if index:
                    self.log(
                        "[cache] Existing cache is not writable; using a new "
                        "runtime cache: "
                        f"{cache_root}"
                    )
                return cache_root
            except (PermissionError, FileExistsError, NotADirectoryError) as exc:
                if index == len(candidates) - 1:
                    raise PermissionError(
                        "Cannot prepare the EleSim runtime cache. "
                        f"Check the permissions and type of this path: {cache_root}"
                    ) from exc
                continue
        raise RuntimeError("no runtime cache candidate exists")

    def _prepare_build_root(self) -> Path:
        """Select a writable generated-context root without adopting links.

        Older installers could leave ``containers/build`` owned by root after
        a privileged Docker build.  Updating should preserve that evidence,
        not recursively chmod or delete it.  A private sibling context is
        sufficient because the generated Compose file records the selected
        path explicitly.
        """

        legacy = self.container_root / "build"
        fallback = self.container_root / ".runtime-build"
        for candidate in (legacy, fallback):
            if candidate.is_symlink():
                raise ValueError(f"image context root must not be a symlink: {candidate}")
        candidates = (fallback, legacy) if fallback.exists() else (legacy, fallback)
        for index, candidate in enumerate(candidates):
            try:
                candidate.mkdir(mode=0o700, parents=True, exist_ok=True)
                candidate.chmod(0o700)
                # A context may contain role directories from a previous
                # generation.  Directory write/execute access is the
                # authority needed by the replacement operation; never use
                # os.access on a symlink.
                for child in candidate.iterdir():
                    if child.is_symlink():
                        raise ValueError(
                            f"symlinks are not allowed below the image context root: {child}"
                        )
                    if child.is_dir() and not os.access(
                        child, os.W_OK | os.X_OK, effective_ids=True
                    ):
                        raise PermissionError(child)
                if index:
                    self.log(
                        "[build] Existing image context is not writable; using "
                        "a new context: "
                        f"{candidate}"
                    )
                return candidate
            except (PermissionError, FileExistsError, NotADirectoryError) as exc:
                if index == len(candidates) - 1:
                    raise PermissionError(
                        "Cannot prepare the EleSim image context. "
                        f"Check the permissions and type of this path: {candidate}"
                    ) from exc
        raise RuntimeError("No image context candidate exists")

    def _validate_source(self) -> None:
        root = self.state.source_path
        required = [
            root / "payload/runtime/common/protocol/pyproject.toml",
            root / "payload/runtime/common/elesim_interfaces/package.xml",
            root / "payload/runtime/common/elesim_interfaces/CMakeLists.txt",
            root / "payload/runtime/common/elesim_interfaces/msg/RgbdFrame.msg",
            root / "payload/runtime/common/elesim_interfaces/msg/EncodedRgbdFrame.msg",
            root / "payload/runtime/docker/setup/app/pyproject.toml",
            root / "payload/runtime/docker/shared/Dockerfile.app",
            root / "payload/runtime/docker/shared/install_go2_pympc.sh",
            root / "payload/runtime/docker/shared/generate_go2_pympc.py",
            root / "payload/runtime/docker/shared/install_jetson_cuda.sh",
            root / "payload/runtime/docker/shared/install_curobo.sh",
            root / "payload/runtime/docker/shared/patch_curobo.py",
            root / "payload/runtime/docker/setup/Dockerfile",
            root / "payload/runtime/docker/setup/tools-entrypoint",
            root / "payload/runtime/docker/shared/robotpkg.asc",
        ]
        required.extend(
            path
            for role in self.state.roles
            for path in (
                root / "payload/runtime/docker" / role / "app/pyproject.toml",
                root / "payload/runtime/docker" / role / "requirements.lock",
                root / "payload/runtime/docker" / role / "entrypoint",
            )
        )
        if "sim" in self.state.roles:
            required.append(root / "payload/data/models/assemblies/zed-mini/bundle.json")
            required.append(root / "payload/data/models/assemblies/d435/bundle.json")
            required.append(root / "payload/data/models/objects/demo_box.obj")
        if any(role in self.state.roles for role in ("pilot", "sim")):
            required.extend(root / "payload/data/models/planning/zed-mini" / name
                            for name in ("arm.urdf", "robot.yml", "metadata.json"))
        if "pilot" in self.state.roles:
            required.append(root / "payload/runtime/docker/pilot/requirements.jetson.lock")
            required.extend(root / relative for relative in (
                "payload/config/pilot/world.yaml",
                "payload/config/pilot/wrap_grasp.yaml",
                "payload/data/policies/wrap-grasp/policy.pt",
                "payload/data/policies/wrap-grasp/interface.json",
            ))
            # Reject unsupported Jetson GPU stacks before touching owned files.
            self._role_build_args("pilot")
            required.append(root / "payload/config/pilot/imu_models/identity.json")
            required.append(root / "payload/data/models/arm/default.json")
            required.append(root / "payload/data/models/perception/yolov8n-seg.pt")
            required.append(root / "payload/data/policies/wrap-grasp/README.md")
        if {"pilot", "sim"}.intersection(self.state.roles):
            required.append(
                root / "payload/data/calibration/cameras/zed_mini.hand_eye.json"
            )
            required.append(root / "payload/data/calibration/cameras/d435.hand_eye.json")
        missing = [path for path in required if not path.is_file()]
        if missing:
            rendered = "\n".join(f"  - {path}" for path in missing)
            raise FileNotFoundError(
                f"Container installation source is incomplete:\n{rendered}"
            )

    def _copy_runtime_data(self) -> None:
        root = self.state.source_path
        data_root = self.state.prefix_path / "data"
        for role in self.state.roles:
            target = app_directory(self.state, role)
            copy_app_config_tree(
                root / "payload/config" / role,
                target / "config",
                role,
            )
            bind_installed_data_paths(
                target / "config",
                role,
                runtime_data_root=Path("/opt/elesim/data"),
            )
            self._copy_role_payload_data(root, data_root, role)

    def _copy_role_payload_data(self, root: Path, data_root: Path, role: str) -> None:
        """Copy only the immutable data consumed by one Docker role."""

        if role in {"pilot", "sim"}:
            _copy_tree(root / "payload/data/calibration", data_root / "calibration")
            _copy_tree(root / "payload/data/models/planning", data_root / "models/planning")
        if role == "pilot":
            from .completion_assets import supply
            supply(data_root / "models/adapointr", log=self.log)
            _copy_tree(root / "payload/data/models/arm", data_root / "models/arm")
            _copy_tree(
                root / "payload/data/models/perception",
                data_root / "models/perception",
            )
            _copy_tree(root / "payload/data/policies", data_root / "policies")
        elif role == "sim":
            _copy_tree(
                root / "payload/data/models/assemblies",
                data_root / "models/assemblies",
            )
            _copy_tree(
                root / "payload/data/models/objects",
                data_root / "models/objects",
            )

    def _copy_runtime_snapshot(self, *, snapshot: Path | None = None) -> None:
        """Refresh the scoped release input snapshot without link traversal."""

        if snapshot is None:
            snapshot = self.container_root / "runtime-snapshot"
        elif os.path.lexists(snapshot):
            raise ValueError("candidate runtime snapshot must be a fresh path")
        for current in (snapshot, *snapshot.parents):
            if current.is_symlink():
                raise ValueError(f"runtime snapshot path must not be a symlink: {current}")
        _reset_generated_context(snapshot)
        config_root = snapshot / "config"
        data_root = snapshot / "data"
        config_root.mkdir(parents=True, mode=0o700)
        data_root.mkdir(mode=0o700)
        source_root = self.state.source_path
        for role in self.state.roles:
            source_config = source_root / "payload/config" / role
            # Unlike mutable app config, release templates retain the complete
            # source role directory (including public examples).  Publication
            # hashes this exact tree and instances consume the pinned copy.
            _copy_source_tree(source_config, config_root / role)
            self._copy_role_payload_data(source_root, data_root, role)

    @cached_property
    def _build_resources(self) -> BuildResources:
        return detect_build_resources(
            docker_context=self.state.container_network.docker_context,
            jetson=detect_jetson_l4t() is not None,
        )

    @cached_property
    def _native_recipe(self) -> bool:
        # An instance overwrite may target an older, unmodified source tree.
        path = self.state.source_path / "payload/runtime/docker/shared/Dockerfile.app"
        return path.is_file() and b"ARG ELESIM_CUROBO_INPUT=" in path.read_bytes()

    def _compose_build_args(self, role: str) -> dict[str, str]:
        """Worker limits control scheduling, so keep them out of image identity."""
        args = self._role_build_args(role)
        if self._native_recipe and role in ("sim", "pilot"):
            policy = self._build_resources
            args["ELESIM_BUILD_JOBS"] = str(policy.jobs)
            if role == "sim":
                args.update(CASADI_BUILD_JOBS=str(policy.casadi_jobs),
                            ELESIM_QUADRANTS_JOBS=str(policy.quadrants_jobs))
            if role == "pilot" and args["COMPUTE_MODE"] != "cpu":
                args.update(ELESIM_CUROBO_JOBS=str(policy.jobs),
                            ELESIM_CUROBO_INPUT="native-input",
                            ELESIM_NVCC_THREADS=str(policy.nvcc_threads))
        return args

    def _role_build_args(self, role: str) -> dict[str, str]:
        args = {
            "ROLE": role,
            "BASE_IMAGE": self._ROS_BASE_IMAGE,
            "COMPUTE_MODE": docker_build_compute_mode(self.state.compute.gpu_mode),
            "INSTALL_GO2_MPC": "1" if self.state.install_go2_mpc else "0",
            "INSTALL_GO2_PYMPC": "1" if self.state.install_go2_mpc else "0",
        }
        if role == "pilot" and args["COMPUTE_MODE"] != "cpu":
            l4t = detect_jetson_l4t()
            if l4t is not None:
                if l4t[:2] not in {(36, 4), (36, 5)}:
                    raise ValueError("Jetson Pilot GPU requires L4T 36.4/36.5 (JetPack 6.1/6.2, CUDA 12.6)")
                args["PILOT_TORCH_STACK"] = "jetson-cu126"
        return args

    def _write_role_context(self, role: str) -> None:
        root = self.state.source_path
        context = self._build_root / role
        _reset_generated_context(context)
        source = root / "payload/runtime/docker" / role
        _copy_source_tree(source, context)
        if self._native_recipe and role == "pilot":
            (context / "native-input").mkdir()
        # The native compiler stage consumes only SEE sources. Keep its COPY
        # input valid for roles where the shared Dockerfile skips compilation.
        native = context / "see-native"
        if role == "pilot":
            _copy_source_tree(source / "app/elesim_pilot/vision/see_native", native)
        else:
            native.mkdir()
        dockerfile = context / "Dockerfile"
        shared_recipe = root / "payload/runtime/docker/shared/Dockerfile.app"
        recipes = [shared_recipe]
        if role == "sim":
            # Fail before fingerprinting. A partial source tree otherwise builds
            # a valid-looking image with stock Genesis and no stationary hold.
            genesis = context / "app/elesim_sim/simulation/genesis"
            builder = context / "quadrants/Dockerfile.stage"
            tail = context / "Dockerfile.final"
            import_recipe = genesis / "Dockerfile.import"
            inputs = (builder, tail, import_recipe, genesis / "verify_engine.py",
                      genesis / "stationary_joints.patch", genesis / "rigid_substeps.patch",
                      genesis / "frozen_import.patch", context / "quadrants/build.sh",
                      context / "quadrants/newton-args.patch", context / "quadrants/whole-kernel-cse.patch",
                      context / "quadrants/scene-compile.patch")
            missing = [str(path.relative_to(context)) for path in inputs if not path.is_file() or not path.stat().st_size]
            if missing:
                raise ValueError("Incomplete Sim engine build inputs: " + ", ".join(missing))
            recipes = [builder, shared_recipe, tail, import_recipe]
        dockerfile.write_bytes(b"\n".join(recipe.read_bytes() for recipe in recipes))
        shutil.copy2(root / "payload/runtime/docker/shared/robotpkg.asc", context / "robotpkg.asc")
        for name in ("install_go2_pympc.sh", "generate_go2_pympc.py", "install_jetson_cuda.sh", "install_curobo.sh", "patch_curobo.py"):
            shutil.copy2(root / "payload/runtime/docker/shared" / name, context / name)
        if self._role_build_args(role).get("PILOT_TORCH_STACK") == "jetson-cu126":
            shutil.copy2(source / "requirements.jetson.lock", context / "requirements.lock")
        _copy_source_tree(root / "payload/runtime/common/protocol", context / "protocol")
        _copy_source_tree(
            root / "payload/runtime/common/elesim_interfaces",
            context / "interfaces/elesim_interfaces",
        )
        expected_entrypoint = _entrypoint(role)
        entrypoint = context / "entrypoint"
        if entrypoint.read_text(encoding="utf-8") != expected_entrypoint:
            raise ValueError(f"prepacked {role} entrypoint does not match runtime contract")
        (context / "entrypoint").chmod(0o755)
        # Bootstrap omits the wheel release recipe. Full Git archives include
        # it, but this build only consumes the generated application recipe.
        (context / "Dockerfile.release").unlink(missing_ok=True)
        # A private SSH job often inherits umask 077. Keep its staging parent
        # private and make the Docker inputs deterministic for non-root users.
        dockerfile.chmod(0o644)
        for directory in context.rglob("*"):
            if directory.is_dir() and not directory.is_symlink():
                directory.chmod(0o755)
        fingerprint = _build_context_fingerprint(
            context,
            build_args=self._role_build_args(role),
        )
        self._image_fingerprints[role] = fingerprint

    def _write_tools_context(self) -> None:
        root = self.state.source_path
        context = self._build_root / "tools"
        _reset_generated_context(context)
        source = root / "payload/runtime/docker/setup"
        _copy_source_tree(source, context)
        (context / "tools-entrypoint").chmod(0o755)
        _copy_source_tree(root / "payload/runtime/common/protocol", context / "protocol")
        _copy_source_tree(
            root / "payload/runtime/common/elesim_interfaces",
            context / "interfaces/elesim_interfaces",
        )
        fingerprint = _build_context_fingerprint(context)
        self._image_fingerprints["tools"] = fingerprint
        self._image_fingerprints[self._image_name("tools")] = fingerprint

    def _write_developer_context(self) -> None:
        context = self._build_root / "development"
        workspace = self.state.developer_attachment.workspace_path
        if workspace is None:
            raise ValueError("developer image context requires an active workspace")
        # The attachment executes the separately selected checkout mounted at
        # ``ELESIM_WORKSPACE``.  Build its tool image from that same checkout;
        # using the installer/update source here would let dev dependencies and
        # runtime contracts silently drift from the code being tested.
        write_developer_context(source_root=workspace, context=context)
        fingerprint = _build_context_fingerprint(
            context,
            build_args={
                "USERNAME": resolve_developer_username(),
                "UID": str(os.getuid()),
                "GID": str(os.getgid()),
                "COMPUTE_MODE": docker_build_compute_mode(self.state.compute.gpu_mode),
                "INSTALL_GO2_MPC": "1" if self.state.install_go2_mpc else "0",
                "INSTALL_GO2_PYMPC": "1" if self.state.install_go2_mpc else "0",
            },
        )
        self._image_fingerprints["dev"] = fingerprint
        self._image_fingerprints[self._image_name("dev")] = fingerprint

    def _write_compose(self) -> None:
        services: dict[str, object] = {}
        if self.state.container_network.uses_tailscale_sidecar:
            services["tailscale"] = self._tailscale_service()
        for role in self.state.roles:
            services[role] = self._role_service(role)
        if self.state.turn.managed:
            services["coturn"] = self._coturn_service()
        if self.state.developer_attachment.enabled:
            dev_wslg = self.state.developer_attachment.wslg and detect_install_wslg()
            dev = developer_service(
                wslg=dev_wslg,
                state=self.state,
                context=self._build_root / "development",
                data_root=self._runtime_cache_root / "developer",
                install_uuid=self._install_uuid,
                build_fingerprint=self._image_fingerprints["dev"],
                image=self._image_name("dev"),
                container_name=self._infra_container_name("dev"),
                project=(self._compose_project if self._scoped_namespace else None),
            )
            if self._native_recipe:
                policy = self._build_resources
                dev["build"]["args"].update(
                    ELESIM_BUILD_JOBS=str(policy.jobs),
                    CASADI_BUILD_JOBS=str(policy.casadi_jobs),
                    ELESIM_QUADRANTS_JOBS=str(policy.quadrants_jobs),
                )
            if dev_wslg and self.state.compute.gpu_mode != "cpu":
                self._apply_wslg_graphics(dev, self.state.compute, optional=True)
            services["dev"] = dev
        services["tools"] = self._tools_service()
        if self.state.container_network.uses_tailscale_sidecar:
            services["runtime-tools"] = self._runtime_tools_service()
        services["manager"] = self._manager_service()
        payload = {"name": self._compose_project, "services": services}
        destination = self.container_root / "compose.yaml"
        destination.parent.mkdir(parents=True, exist_ok=True)
        if os.path.lexists(destination):
            metadata = os.lstat(destination)
            if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISREG(metadata.st_mode):
                raise ValueError(f"Compose manifest must be a regular file: {destination}")
        rendered = yaml.safe_dump(payload, sort_keys=False, allow_unicode=True)
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=destination.parent,
            prefix=f".{destination.name}.", delete=False,
        ) as handle:
            handle.write(rendered)
            temporary = Path(handle.name)
        try:
            os.replace(temporary, destination)
        finally:
            if temporary.exists():
                temporary.unlink()

    def _role_service(
        self,
        role: str,
        *,
        config_root: Path | None = None,
        cache_root: Path | None = None,
        data_root: Path | None = None,
        keystore_root: Path | None = None,
        enclave: str | None = None,
        instance_scoped: bool = False,
        compute: ComputeSettings | None = None,
    ) -> dict[str, object]:
        if instance_scoped:
            if config_root is None or cache_root is None or data_root is None:
                raise ValueError(
                    "instance-scoped role services require explicit config, cache and data roots"
                )
            if self.state.dds.security_profile not in {"trusted-network", "sros2"}:
                raise ValueError("instance-scoped role services require trusted-network or sros2")
            if self.state.dds.security_profile == "sros2":
                if keystore_root is None or not enclave:
                    raise ValueError("instance-scoped SROS2 services require explicit keystore and enclave")
                if keystore_root == app_keystore_path(self.state, role):
                    raise ValueError("instance-scoped SROS2 services must not use a legacy shared keystore")
            elif keystore_root is not None or enclave:
                raise ValueError("trusted-network instance services must not receive SROS2 views")

        def checked_root(value: Path, *, name: str) -> Path:
            path = Path(value)
            if not path.is_absolute():
                raise ValueError(f"{name} must be an absolute path")
            # Reject symlink ancestors lexically; resolving first would erase
            # the very escape that must be detected by the caller.
            probe = path
            while True:
                if os.path.lexists(probe) and probe.is_symlink():
                    raise ValueError(f"{name} may not have a symlink ancestor: {path}")
                if probe == probe.parent:
                    break
                probe = probe.parent
            return path

        context = self._build_root / role
        role_root = app_directory(self.state, role)
        selected_config = checked_root(
            config_root if config_root is not None else role_root / "config",
            name="config_root",
        )
        selected_cache = checked_root(
            cache_root if cache_root is not None else self._runtime_cache_root,
            name="cache_root",
        )
        selected_data = checked_root(
            data_root if data_root is not None else self.state.prefix_path / "data",
            name="data_root",
        )
        if instance_scoped and (
            selected_config == role_root / "config"
            or selected_cache == self._runtime_cache_root
            or selected_data == self.state.prefix_path / "data"
        ):
            raise ValueError("instance-scoped role services must not use legacy shared roots")
        if instance_scoped:
            selected_roots = (selected_config, selected_cache, selected_data)
            if keystore_root is not None:
                selected_roots += (checked_root(keystore_root, name="keystore_root"),)
            for index, current in enumerate(selected_roots):
                for other in selected_roots[index + 1 :]:
                    if _is_within(current, other) or _is_within(other, current):
                        raise ValueError("instance-scoped roots overlap")
            systems = {
                parts[index + 1]
                for root in selected_roots
                for parts in (root.parts,)
                for index, part in enumerate(parts[:-1])
                if part == "instances"
            }
            if len(systems) > 1:
                raise ValueError("instance-scoped roots belong to different systems")
        image = self._image_name(role)
        service: dict[str, object] = {
            "image": image,
            "container_name": self._container_name(role),
            "build": {
                "context": str(context),
                "labels": self._image_build_labels(image),
                "args": self._compose_build_args(role),
            },
            "network_mode": self._runtime_network_mode(),
            "labels": {DOCKER_INSTALL_UUID_LABEL: self._install_uuid},
            "restart": "unless-stopped" if role != "ui" else "no",
            # GPU processes can hold hundreds of GiB. Ubuntu apport uses this
            # hard limit when deciding whether to write the raw process core.
            "ulimits": {"core": {"soft": 0, "hard": 0}},
            "logging": {
                "driver": DOCKER_LOGGING["driver"],
                "options": dict(DOCKER_LOGGING["options"]),
            },
            "environment": self._dds_environment(
                role,
                keystore_override=keystore_root,
                enclave_override_value=enclave,
            ),
            "volumes": [
                f"{selected_config}:/opt/elesim/config:ro",
            ],
        }
        if not instance_scoped:
            service["volumes"].append(  # type: ignore[union-attr]
                f"{app_keystore_path(self.state, role)}:"
                f"{app_keystore_path(self.state, role)}:ro"
            )
        elif self.state.dds.security_profile == "sros2":
            assert keystore_root is not None
            service["volumes"].append(  # type: ignore[union-attr]
                f"{keystore_root}:{keystore_root}:ro"
            )
        if role in {"pilot", "sim", "ui"}:
            service["volumes"].append(  # type: ignore[union-attr]
                f"{selected_data}:/opt/elesim/data:ro"
            )
        self._apply_tailscale_dependency(service)
        if role == "pilot":
            storage = selected_cache.parent / "pilot-state" if instance_scoped else selected_cache / "pilot-state"
            if storage.is_symlink():
                raise ValueError("Pilot state path must not be a symlink")
            service["environment"]["XDG_STATE_HOME"] = "/var/lib/elesim-pilot"
            service["volumes"].append(f"{storage}:/var/lib/elesim-pilot:rw")
        if role == "sim":
            # Genesis writes its cache through ``Path.home()``/XDG.  General
            # role containers used to run as root, which made the host bind
            # mount root-owned and caused the next normal-user
            # ``elesim-update`` to fail while chmod-ing ``cache/genesis``.
            # Sim needs no privileged host access; keep its writable state
            # owned by the installing operator instead.
            service["user"] = f"{os.getuid()}:{os.getgid()}"
            service["environment"].update(  # type: ignore[union-attr]
                {
                    "HOME": "/tmp",
                    "XDG_CACHE_HOME": "/tmp/elesim-cache",
                    "NUMBA_CACHE_DIR": "/tmp/elesim-cache/numba",
                    # If a legacy/root-owned bind mount is unusable, Sim's
                    # stdlib cache bootstrap derives a stable private fallback
                    # from this host-side cache identity.  Keeping it stable
                    # prevents every restart from leaking another /tmp tree,
                    # while distinct instance cache roots remain isolated.
                    "ELESIM_CACHE_NAMESPACE": hashlib.sha256(
                        str(selected_cache).encode("utf-8")
                    ).hexdigest()[:16],
                    "ELESIM_WEBRTC_ENCODER": "${ELESIM_WEBRTC_ENCODER:-}",
                    # Keep H.264 RTP packets below the effective Tailscale /
                    # TURN path MTU.  The host may override this only within
                    # the bounded range enforced by the Sim media worker.
                    "ELESIM_WEBRTC_RTP_PAYLOAD_MAX": (
                        "${ELESIM_WEBRTC_RTP_PAYLOAD_MAX:-1000}"
                    ),
                }
            )
            service["environment"]["ELESIM_SIM_VIEWER"] = "${ELESIM_SIM_VIEWER:-}"  # type: ignore[index]
            service["volumes"].extend(  # type: ignore[union-attr]
                (
                    f"{selected_cache}:/tmp/elesim-cache:rw",
                )
            )
            service["shm_size"] = "2gb"
            service["ipc"] = "private" if instance_scoped else "host"
            if self.state.turn.managed:
                secret = self.state.turn.secret_path
                if secret is None:
                    raise ValueError("managed Coturn requires a TURN secret file")
                service["volumes"].append(  # type: ignore[union-attr]
                    f"{secret}:/run/secrets/turn.secret:ro"
                )
            elif self.state.turn.mode == "external":
                credentials = self.state.turn.credential_path
                if credentials is None:
                    raise ValueError(
                        "external TURN on Sim requires a credential file"
                    )
                service["volumes"].append(  # type: ignore[union-attr]
                    f"{credentials}:/run/secrets/turn.credentials.json:ro"
                )
        if role in {"sim", "ui"}:
            self._apply_x11_display(
                service,
                # Sim authenticates through the narrowly scoped xhost
                # local-user ACL established at launch.  Baking an authority
                # path discovered during installation into Compose can become
                # stale before a later non-interactive manager launch and make
                # Xlib send the wrong cookie despite the valid ACL. UI uses the
                # same host-user session/ACL preflight as the optional Viewer.
                include_xauthority=False,
            )
        if role == "ui":
            service["environment"]["LIBGL_ALWAYS_SOFTWARE"] = (  # type: ignore[index]
                "${ELESIM_UI_SOFTWARE_GL:-1}"
            )
            selected = compute or self.state.ui_compute
            service["user"] = f"{os.getuid()}:{os.getgid()}"
            service["environment"]["HOME"] = "/tmp"
            if selected is not None:
                selected.validate()
                self._apply_compute(service, compute=selected)
                service["environment"]["LIBGL_ALWAYS_SOFTWARE"] = "1" if selected.gpu_mode == "cpu" else "0"
                if selected.gpu_mode != "cpu":
                    self._apply_ui_gpu_graphics(service, selected)
        if role in {"pilot", "sim"}:
            self._apply_compute(service, compute=compute)
            if role == "sim" and "NVIDIA_DRIVER_CAPABILITIES" in service["environment"]:
                # NVENC needs the driver's video libraries in addition to the
                # compute/graphics libraries used by Genesis rendering.
                service["environment"]["NVIDIA_DRIVER_CAPABILITIES"] += ",video"
                if detect_install_wslg():
                    self._apply_wslg_graphics(service, compute or self.state.compute)
        return service

    def _image_build_labels(self, image: str) -> dict[str, str]:
        try:
            fingerprint = self._image_fingerprints[image]
        except KeyError as exc:
            raise RuntimeError(
                f"image context fingerprint is unavailable: {image}"
            ) from exc
        labels = {
            DOCKER_INSTALL_UUID_LABEL: self._install_uuid,
            DOCKER_BUILD_FINGERPRINT_LABEL: fingerprint,
        }
        if self._scoped_namespace:
            # Release publication validates image provenance independently of
            # the Compose owner guard. Legacy ``:local`` images retain their
            # historical label set.
            labels["com.docker.compose.project"] = self._compose_project
        return labels

    @staticmethod
    def _apply_ui_gpu_graphics(service: dict[str, object], compute: ComputeSettings) -> None:
        environment = service["environment"]
        assert isinstance(environment, dict)
        environment["NVIDIA_DRIVER_CAPABILITIES"] = "graphics,display,utility"
        if not detect_install_wslg():
            environment.update({
                "__GLX_VENDOR_LIBRARY_NAME": "nvidia",
                "__NV_PRIME_RENDER_OFFLOAD": "1",
            })
            return

        ContainerInstaller._apply_wslg_graphics(service, compute)
        environment["ELESIM_UI_GRAPHICS_BACKEND"] = "wslg"
        environment["LD_LIBRARY_PATH"] = "/usr/lib/wsl/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64"

    @staticmethod
    def _apply_wslg_graphics(
        service: dict[str, object], compute: ComputeSettings, *, optional: bool = False
    ) -> None:
        environment = service["environment"]
        assert isinstance(environment, dict)
        # WSLg OpenGL uses Mesa's D3D12 driver, including on NVIDIA hardware.
        # A CUDA reservation alone does not expose the WSL graphics device or
        # libraries. Mesa selects by adapter name, not CUDA index/UUID.
        devices = detect_install_gpu_devices()
        if optional and not devices:
            return
        if compute.gpu_mode == "specific":
            selected = [gpu for gpu in devices if compute.gpu_device in (gpu.index, gpu.uuid)]
            if len(selected) != 1:
                raise ValueError("WSLg GPU selection is missing from the host GPU inventory")
            adapter = selected[0].name.strip()
            if sum(adapter.casefold() in gpu.name.casefold() for gpu in devices) != 1:
                raise ValueError(
                    "WSLg cannot distinguish the selected GPU by adapter name; "
                    "choose Free or disable GPU acceleration"
                )
        else:
            if not devices:
                raise ValueError("WSLg GPU acceleration requires a host GPU inventory")
            adapter = devices[0].name.strip()
        if not adapter:
            raise ValueError("WSLg GPU adapter name is empty")
        environment.update({
            "__GLX_VENDOR_LIBRARY_NAME": "mesa",
            "GALLIUM_DRIVER": "d3d12",
            "MESA_D3D12_DEFAULT_ADAPTER_NAME": adapter,
        })
        service.setdefault("devices", []).append("/dev/dxg:/dev/dxg")
        service["volumes"].append("/usr/lib/wsl:/usr/lib/wsl:ro")

    @staticmethod
    def _apply_x11_display(
        service: dict[str, object], *, include_xauthority: bool = True
    ) -> None:
        """Expose the host X11 display to graphical role containers.

        Sim remains headless unless ``ELESIM_SIM_VIEWER=1`` is injected by the
        ``elesim-up --view`` wrapper.  Keeping the display transport in the
        generated Compose file lets that one-shot choice work without
        mutating generated configuration or requiring a second installation.
        """

        environment = service["environment"]
        volumes = service["volumes"]
        if not isinstance(environment, dict) or not isinstance(volumes, list):
            raise TypeError("graphical service must have mapping environment and list volumes")
        environment["DISPLAY"] = "${DISPLAY:-:0}"
        volumes.append("/tmp/.X11-unix:/tmp/.X11-unix:rw")
        xauthority = os.environ.get("XAUTHORITY", "").strip()
        if (
            include_xauthority
            and xauthority
            and Path(xauthority).expanduser().is_file()
        ):
            authority_path = Path(xauthority).expanduser().resolve()
            environment["XAUTHORITY"] = str(authority_path)
            volumes.append(f"{authority_path}:{authority_path}:ro")

    def _coturn_service(
        self,
        *,
        instance_scoped: bool = False,
        service_key: str = "coturn",
        sim_service_key: str = "sim",
        turn=None,
    ) -> dict[str, object]:
        selected_turn = self.state.turn if turn is None else turn
        if selected_turn.mode != "managed":
            raise ValueError("Coturn service requires managed TURN")
        secret = selected_turn.secret_path
        if secret is None:
            raise ValueError("managed Coturn requires a TURN secret file")
        if instance_scoped:
            if self.state.dds.security_profile != "sros2":
                raise ValueError("managed instance Coturn requires the sros2 profile")
            labels = {
                DOCKER_INSTALL_UUID_LABEL: self._install_uuid,
                "io.elesim.system_id": self.state.dds.system_id,
                "io.elesim.endpoint_id": "coturn",
                "io.elesim.role": "sim",
                "io.elesim.service_kind": "coturn",
            }
            if self._container_naming == CONTAINER_NAMING_SYSTEM:
                container = system_container_name(
                    self.state.dds.system_id,
                    "coturn",
                    install_name=self._install_name,
                )
            else:
                container = scoped_container_name(self._install_uuid, service_key)
        else:
            labels = {DOCKER_INSTALL_UUID_LABEL: self._install_uuid}
            container = self._infra_container_name("coturn")
        command = (
            'secret="$$(cat /run/secrets/turn.secret)"; '
            'test -n "$$secret"; '
            'external_ip_arg=""; '
            'if [ -n "$$TURN_PUBLIC_IP" ]; then '
            'external_ip_arg="--external-ip=$$TURN_PUBLIC_IP"; '
            'fi; '
            "exec turnserver -n --log-file=stdout --fingerprint "
            "--use-auth-secret --no-multicast-peers --no-tls --no-dtls "
            f"--listening-port={selected_turn.effective_listen_port} "
            f"--min-port={selected_turn.effective_relay_min_port} "
            f"--max-port={selected_turn.effective_relay_max_port} "
            '--realm="$$TURN_REALM" $$external_ip_arg '
            '--static-auth-secret="$$secret"'
        )
        service: dict[str, object] = {
            "image": "coturn/coturn:4.14.0-r0-alpine",
            "container_name": container,
            "labels": labels,
            "network_mode": self._runtime_network_mode(),
            # The bind-mounted secret is owned by the installing host user and
            # deliberately remains 0600.  Run Coturn under that exact UID/GID
            # instead of the image's `nobody` account so the mount is readable.
            "user": f"{os.getuid()}:{os.getgid()}",
            "restart": "unless-stopped",
            "logging": {
                "driver": DOCKER_LOGGING["driver"],
                "options": dict(DOCKER_LOGGING["options"]),
            },
            "entrypoint": ("/bin/sh", "-ec"),
            # Compose's scalar command form is shell-split. Pass one explicit
            # script argument so `sh -ec` receives the complete command.
            "command": (command,),
            "environment": {
                "TURN_REALM": selected_turn.realm,
                "TURN_PUBLIC_IP": selected_turn.public_host,
            },
            "volumes": (f"{secret}:/run/secrets/turn.secret:ro",),
            "tmpfs": ("/var/lib/coturn",),
            "depends_on": (sim_service_key,),
        }
        if self.state.container_network.uses_tailscale_sidecar:
            service["depends_on"] = {
                "tailscale": {"condition": "service_healthy"},
                sim_service_key: {"condition": "service_started"},
            }
        return service

    def _tailscale_service(self) -> dict[str, object]:
        settings = self.state.container_network
        state_path = settings.tailscale_state_path
        if not settings.uses_tailscale_sidecar or state_path is None:
            raise ValueError("Tailscale sidecar settings are incomplete")
        return {
            "image": TAILSCALE_IMAGE,
            "container_name": self._infra_container_name("tailscale"),
            "hostname": settings.tailscale_hostname,
            "labels": {DOCKER_INSTALL_UUID_LABEL: self._install_uuid},
            "restart": "unless-stopped",
            # Bypass containerboot: the bounded wrapper below exclusively owns
            # interactive login, while this service starts only the daemon.
            "entrypoint": ("tailscaled",),
            "command": (
                "--statedir=/var/lib/tailscale",
                "--socket=/tmp/tailscaled.sock",
                "--tun=tailscale0",
            ),
            "devices": ("/dev/net/tun:/dev/net/tun",),
            "cap_add": ("NET_ADMIN", "NET_RAW"),
            "volumes": (f"{state_path}:/var/lib/tailscale:rw",),
            "healthcheck": {
                "test": (
                    "CMD-SHELL",
                    "tailscale --socket=/tmp/tailscaled.sock status --json "
                    "| grep -Eq '\"BackendState\"[[:space:]]*:[[:space:]]*\"Running\"'",
                ),
                "interval": "2s",
                "timeout": "2s",
                "retries": 60,
                "start_period": "2s",
            },
        }

    def _runtime_network_mode(self) -> str:
        if self.state.container_network.uses_tailscale_sidecar:
            return "service:tailscale"
        return "host"

    def _apply_tailscale_dependency(self, service: dict[str, object]) -> None:
        if self.state.container_network.uses_tailscale_sidecar:
            service["depends_on"] = {
                "tailscale": {"condition": "service_healthy"}
            }

    def _apply_compute(
        self,
        service: dict[str, object],
        *,
        compute: ComputeSettings | None = None,
    ) -> None:
        # Scoped instance preparation supplies its immutable policy here. The
        # default remains the install-level policy for legacy/general Compose.
        selected = self.state.compute if compute is None else compute
        selected.validate()
        environment = service["environment"]
        assert isinstance(environment, dict)
        if selected.gpu_mode == "cpu":
            environment["CUDA_VISIBLE_DEVICES"] = ""
            return
        if detect_jetson_l4t() is not None:
            # JetPack's CSV-mode hook cannot be invoked by --gpus alone.
            # Retain the reservation (including an exact device_ids policy),
            # but enter it through the NVIDIA runtime rather than plain runc.
            service["runtime"] = "nvidia"
        environment["NVIDIA_DRIVER_CAPABILITIES"] = "compute,utility,graphics"
        if selected.gpu_mode == "specific":
            service["deploy"] = {
                "resources": {
                    "reservations": {
                        "devices": (
                            {
                                "driver": "nvidia",
                                "device_ids": (selected.gpu_device,),
                                "capabilities": ("gpu",),
                            },
                        )
                    }
                }
            }
        else:
            service["gpus"] = "all"
            # Compose null means "forward it when set, otherwise leave it unset".
            environment["CUDA_VISIBLE_DEVICES"] = None

    def _tools_service(self) -> dict[str, object]:
        context = self._build_root / "tools"
        dds_config = (
            app_directory(self.state, self.state.runtime_roles[0]) / "config" / "cyclonedds.xml"
        )
        volumes = [
            f"{self.state.prefix_path}:{self.state.prefix_path}:rw",
            f"{dds_config}:/opt/elesim/config/cyclonedds.xml:ro",
        ]
        if not _is_within(self.state.source_path, self.state.prefix_path):
            volumes.append(f"{self.state.source_path}:{self.state.source_path}:ro")
        if not _is_within(self.state_path, self.state.prefix_path):
            volumes.append(f"{self.state_path.parent}:{self.state_path.parent}:rw")
        keystore = self.state.dds.keystore_path
        if keystore is not None and not _is_within(keystore, self.state.prefix_path):
            volumes.append(f"{keystore}:{keystore}:ro")
        # The doctor reuses an installed role identity. Managed host bundles
        # deliberately contain no shared doctor/super-user enclave.
        environment = self._dds_environment(
            self.state.runtime_roles[0],
            enclave_override=True,
        )
        environment["HOME"] = "/tmp"
        environment["ELESIM_OPERATOR_HOME"] = str(operator_home())
        # Preserve the outer host account for setup/update runs launched from
        # this service.  The tools image runs as the numeric host UID and
        # deliberately has no host passwd database to resolve it.
        environment["ELESIM_HOST_USER"] = _resolve_viewer_user()
        environment.update(self._build_resources.host_facts())
        if detect_install_wslg():
            # Scoped registration renders Compose inside the tools image,
            # which has no /dev/dxg or GPU access of its own. Carry only the
            # outer host facts needed for its UI graphics configuration.
            environment["ELESIM_HOST_WSLG"] = "1"
            environment["ELESIM_HOST_GPU_LIST"] = "\n".join(
                f"GPU {gpu.index}: {gpu.name} (UUID: {gpu.uuid})"
                for gpu in detect_install_gpu_devices()
            )
        l4t = detect_jetson_l4t()
        if l4t is not None:
            # Instance registration runs inside this tools service. Preserve
            # the install host fact there so its pure renderer keeps the same
            # GPU runtime when generating endpoint-scoped Compose services.
            environment["ELESIM_HOST_JETSON"] = "1"
            environment["ELESIM_HOST_L4T_RELEASE"] = (
                f"# R{l4t[0]} (release), REVISION: {l4t[1]}.{l4t[2]}"
            )
        service: dict[str, object] = {
            "image": self._image_name("tools"),
            "build": {
                "context": str(context),
                "labels": self._image_build_labels(self._image_name("tools")),
            },
            "network_mode": "host",
            "labels": {DOCKER_INSTALL_UUID_LABEL: self._install_uuid},
            "profiles": ("tools",),
            "user": f"{os.getuid()}:{os.getgid()}",
            "environment": environment,
            "volumes": volumes,
        }
        return service

    def _runtime_tools_service(self) -> dict[str, object]:
        service = self._tools_service()
        # Admin tools must remain usable before sidecar enrollment. Runtime
        # namespace checks use this separate service only after login. Give it
        # only immutable runtime inputs so the sidecar machine identity and
        # TURN secret are outside its mount namespace.
        service.pop("build", None)
        service["network_mode"] = "service:tailscale"
        service["depends_on"] = {
            "tailscale": {"condition": "service_healthy"}
        }
        role = self.state.runtime_roles[0]
        config_root = app_directory(self.state, role) / "config"
        dds_config = config_root / "cyclonedds.xml"
        role_keystore = app_keystore_path(self.state, role)
        service["volumes"] = [
            f"{self.state_path}:{self.state_path}:ro",
            f"{config_root}:{config_root}:ro",
            f"{dds_config}:/opt/elesim/config/cyclonedds.xml:ro",
            f"{role_keystore}:{role_keystore}:ro",
        ]
        return service

    def _manager_service(self) -> dict[str, object]:
        context = self._build_root / "tools"
        home = operator_home()
        manager_roots = tuple(
            self.state.prefix_path / name
            for name in ("connections", "authority", "security")
        )
        volumes = [
            f"{home}:{home}:ro",
            *(f"{path}:{path}:rw" for path in manager_roots),
        ]
        if not _is_within(self.state.bin_path, home):
            volumes.append(f"{self.state.bin_path}:{self.state.bin_path}:ro")
        return {
            "image": self._image_name("tools"),
            "build": {
                "context": str(context),
                "labels": self._image_build_labels(self._image_name("tools")),
            },
            "labels": {DOCKER_INSTALL_UUID_LABEL: self._install_uuid},
            "profiles": ("manager",),
            "user": f"{os.getuid()}:{os.getgid()}",
            "environment": {
                "HOME": str(home),
                "ELESIM_OPERATOR_HOME": str(home),
                # The manager mounts the operator home read-only.  Keep
                # Docker/Buildx metadata in the manager's disposable /tmp
                # instead of trying to write ~/.docker on that mount.
                "DOCKER_CONFIG": "/tmp/elesim-docker-config",
                "PYTHONUNBUFFERED": "1",
            },
            "volumes": volumes,
            # The normal home read-only mount supports SSH keys/known_hosts.
            # Mask the exact install secrets subtree so it cannot expose the
            # Tailscale node identity or TURN secret to the manager.
            "tmpfs": (f"{self.state.prefix_path / 'secrets'}:mode=0700",),
        }

    def _remove_legacy_role_wrappers(
        self,
        refresh: OwnershipRefresh | None,
    ) -> None:
        """Remove only manifest-owned per-role wrappers from older installs."""

        if refresh is None:
            return
        owned = {Path(wrapper.path) for wrapper in refresh.wrappers}
        for name in CONTAINER_ROLE_WRAPPER_NAMES:
            path = self.state.bin_path / name
            if path not in owned or not os.path.lexists(path):
                continue
            # ``prepare_ownership_refresh`` has already checked the exact
            # manifest hash and regular-file shape before this mutation.
            path.unlink()
            self.log(f"[cleanup] removed previous role wrapper: {path}")

    def _write_wrappers(self, refresh: OwnershipRefresh | None = None) -> None:
        self._remove_legacy_role_wrappers(refresh)
        write_executable(
            self.state.bin_path / "elesim",
            render_operator_wrapper(
                self.state.bin_path, scoped=self._scoped_namespace, prefix=self.state.prefix_path,
                tailscale=self.state.container_network.uses_tailscale_sidecar,
            ),
        )
        compose = self.container_root / "compose.yaml"
        compose_wrapper = self.state.bin_path / "elesim-compose"
        command = (
            f"{shlex.quote(str(compose_wrapper))} "
            f"-f {shlex.quote(str(compose))}"
        )
        viewer_user = _resolve_viewer_user()
        viewer_state = (
            self.state.prefix_path / "cache/viewer-xhost"
            if {"sim", "ui"}.intersection(self.state.roles)
            else None
        )
        backend_guard = _docker_backend_guard(self.state.container_network)
        guard_containers = (
            (*self._role_container_names.values(), *self._special_container_names.values())
            if self._scoped_namespace
            else (
                *ROLE_CONTAINER_NAMES.values(),
                *LEGACY_ROLE_CONTAINER_NAMES,
                *self._special_container_names.values(),
            )
        )
        if not self._scoped_namespace:
            guard_containers = (*guard_containers, "elesim-jaeger")
        owner_guard = compose_owner_guard(
            compose,
            project=self._compose_project,
            containers=guard_containers,
        )
        guard = backend_guard + owner_guard
        write_executable(
            compose_wrapper,
            "#!/usr/bin/env bash\nset -euo pipefail\n"
            + guard
            + "runtime_cuda_visible_set=0\n"
            + "runtime_cuda_visible=\"\"\n"
            + "runtime_sim_viewer=\"\"\n"
            + "while (($#)); do\n"
            + "  case $1 in\n"
            + "    --elesim-cuda-visible-devices)\n"
            + "      (( $# >= 2 )) || { printf 'CUDA_VISIBLE_DEVICES value is missing.\\n' >&2; exit 64; }\n"
            + "      runtime_cuda_visible=$2\n"
            + "      if [[ -n $runtime_cuda_visible && ! $runtime_cuda_visible =~ ^([0-9]{1,6}|GPU-[A-Za-z0-9_-]{1,124}|MIG-GPU-[A-Za-z0-9_-]{1,116}/[0-9]+/[0-9]+)$ ]]; then\n"
            + "        printf 'CUDA_VISIBLE_DEVICES value is invalid.\\n' >&2\n"
            + "        exit 64\n"
            + "      fi\n"
            + "      if [[ $runtime_cuda_visible =~ ^[0-9]+$ ]] && (( 10#$runtime_cuda_visible > 65535 )); then\n"
            + "        printf 'CUDA_VISIBLE_DEVICES value is invalid.\\n' >&2\n"
            + "        exit 64\n"
            + "      fi\n"
            + "      runtime_cuda_visible_set=1\n"
            + "      shift 2\n"
            + "      ;;\n"
            + "    --elesim-sim-viewer)\n"
            + "      (( $# >= 2 )) || { printf 'Sim viewer value is missing.\\n' >&2; exit 64; }\n"
            + "      [[ $2 == 0 || $2 == 1 ]] || { printf 'Sim viewer value is invalid.\\n' >&2; exit 64; }\n"
            + "      runtime_sim_viewer=$2\n"
            + "      shift 2\n"
            + "      ;;\n"
            + "    *) break ;;\n"
            + "  esac\n"
            + "done\n"
            + (
                "if (( runtime_cuda_visible_set )); then\n"
                "  printf 'A specific GPU is selected by Compose device_ids; do not set CUDA_VISIBLE_DEVICES again.\n' >&2\n"
                "  exit 64\n"
                "fi\n"
                if self.state.compute.gpu_mode == "specific"
                else ""
            )
            + (
                "if (( runtime_cuda_visible_set )); then\n"
                "  printf 'CPU-only installation cannot set CUDA_VISIBLE_DEVICES. Configure GPU mode instead.\n' >&2\n"
                "  exit 64\n"
                "fi\n"
                if self.state.compute.gpu_mode == "cpu"
                else ""
            )
            + "if (( runtime_cuda_visible_set )); then export CUDA_VISIBLE_DEVICES=$runtime_cuda_visible; fi\n"
            + "if [[ -n $runtime_sim_viewer ]]; then export ELESIM_SIM_VIEWER=$runtime_sim_viewer; fi\n"
            + (
                # The base Compose file of a scoped install is an immutable
                # capability/build context.  It is not a runtime graph: role
                # services belong to ``compose.instances.yaml`` and are
                # reached only through ``elesim-instance``.  Keep the
                # install-owned tools/dev/manager/sidecar operations usable,
                # while refusing a direct base-project lifecycle command.
                "if [[ ${ELESIM_SCOPED_COMPOSE_INTERNAL:-0} != 1 ]]; then\n"
                "  scoped_compose_action=\n"
                "  for scoped_compose_arg in \"$@\"; do\n"
                "    case $scoped_compose_arg in\n"
                "      build|config|exec|kill|pause|pull|push|ps|restart|rm|run|scale|start|stop|top|unpause|up|down)\n"
                "        scoped_compose_action=$scoped_compose_arg\n"
                "        break\n"
                "        ;;\n"
                "    esac\n"
                "  done\n"
                "  case $scoped_compose_action in\n"
                "    kill|pause|pull|push|restart|rm|scale|top|unpause|down)\n"
                "      printf '%s\\n' 'The base Compose lifecycle is unavailable for a scoped installation. Use elesim-instance for a registered system.' >&2\n"
                "      exit 78\n"
                "      ;;\n"
                "    run|exec)\n"
                "      scoped_compose_role_target=0\n"
                "      scoped_compose_after_action=0\n"
                "      scoped_compose_skip_value=0\n"
                "      scoped_compose_options=1\n"
                "      for scoped_compose_arg in \"$@\"; do\n"
                "        if (( ! scoped_compose_after_action )); then\n"
                "          [[ $scoped_compose_arg != \"$scoped_compose_action\" ]] || scoped_compose_after_action=1\n"
                "          continue\n"
                "        fi\n"
                "        if (( scoped_compose_skip_value )); then scoped_compose_skip_value=0; continue; fi\n"
                "        if (( scoped_compose_options )); then\n"
                "          case $scoped_compose_arg in\n"
                "            --) scoped_compose_options=0; continue ;;\n"
                "            -e|--env|--env-from-file|--entrypoint|--name|-p|--publish|--pull|-u|--user|-v|--volume|-w|--workdir|--index|-l|--label|--cap-add|--cap-drop) scoped_compose_skip_value=1; continue ;;\n"
                "            --*=*|-e?*|-p?*|-u?*|-v?*|-w?*|-l?*) continue ;;\n"
                "            --rm|-T|--no-TTY|--no-deps|--build|-d|--detach|-i|--interactive|--privileged|--service-ports|--use-aliases|-q|--quiet|--quiet-build|--quiet-pull) continue ;;\n"
                "            -*) printf '%s\\n' 'Unsupported scoped Compose run/exec option.' >&2; exit 64 ;;\n"
                "          esac\n"
                "        fi\n"
                # Only SERVICE is a lifecycle target. COMMAND and its arguments
                # may legitimately contain role names (doctor --instance-role).
                "        case $scoped_compose_arg in pilot|sim|ui|coturn) scoped_compose_role_target=1 ;; esac\n"
                "        break\n"
                "      done\n"
                "      if (( scoped_compose_role_target )); then\n"
                "        printf '%s\\n' 'Direct commands to base role services are unavailable for a scoped installation. Use elesim-instance for a registered system.' >&2\n"
                "        exit 78\n"
                "      fi\n"
                "      ;;\n"
                "    up|start|stop)\n"
                "      scoped_compose_role_target=0\n"
                "      scoped_compose_infrastructure_target=0\n"
                "      for scoped_compose_arg in \"$@\"; do\n"
                "        case $scoped_compose_arg in\n"
                "          pilot|sim|ui|coturn) scoped_compose_role_target=1 ;;\n"
                "          tools|manager|dev|tailscale|runtime-tools) scoped_compose_infrastructure_target=1 ;;\n"
                "        esac\n"
                "      done\n"
                "      if (( scoped_compose_role_target || ! scoped_compose_infrastructure_target )); then\n"
                "        printf '%s\\n' 'The base Compose lifecycle is unavailable for a scoped installation. Use elesim-instance for a registered system.' >&2\n"
                "        exit 78\n"
                "      fi\n"
                "      ;;\n"
              "esac\n"
                "fi\n"
                if self._scoped_namespace
                else ""
            )
            + f"export ELESIM_SERIAL_BUILD={int(self._build_resources.serial_roles)}\n"
            + f"export ELESIM_SERIAL_BUILDER={int(self._build_resources.serial_builder)}\n"
            + f"export ELESIM_NATIVE_BUILDS={int(self._scoped_namespace)}\n"
            + build_cache_wrapper(self.state.prefix_path, self._install_uuid)
            + render_compose_build_progress(self.state.prefix_path)
            + 'if (( ${#elesim_build_guard[@]} )); then exec "${elesim_build_guard[@]}" docker compose "$@"; fi\n'
            + 'exec docker compose "$@"\n',
        )
        application_guard = launch_guard(provisioning_required_path(self.state))
        # Read the installed state at invocation time instead of embedding
        # static peers in a long-lived wrapper.  ``elesim-net configure`` can
        # change peers/interface without reinstalling the wrapper; its
        # namespace-check command then validates the current state.
        runtime_sidecar_guard = ""
        if self.state.container_network.uses_tailscale_sidecar:
            tailscale_wrapper = shlex.quote(
                str(self.state.bin_path / "elesim-tailscale")
            )
            runtime_sidecar_guard = (
                "sidecar_login_status=0\n"
                # Runtime launch must not open a browser or force a new
                # Tailscale authentication.  The explicit operator command
                # ``elesim-tailscale login`` owns that interaction; the
                # idempotent mode only starts the sidecar and accepts an
                # already-running node.
                f"{tailscale_wrapper} login --if-needed || sidecar_login_status=$?\n"
                "if (( sidecar_login_status != 0 )); then\n"
                # Exit 78 is emitted by the pinned Docker backend guard.  It
                # is not an enrollment failure, so preserve its actionable
                # diagnostic instead of obscuring it with a login hint.
                "  if (( sidecar_login_status == 78 )); then\n"
                "    exit \"$sidecar_login_status\"\n"
                "  fi\n"
                "  printf 'Tailscale runtime preparation failed. Run the connection manager security and runtime preparation again, or run %s login.\\n' "
                f"{tailscale_wrapper} >&2\n"
                "  exit \"$sidecar_login_status\"\n"
                "fi\n"
                "sidecar_status_json=\n"
                f"if ! sidecar_status_json=\"$({tailscale_wrapper} status --json "
                "2>/dev/null)\"; then\n"
                "  printf 'Cannot determine Tailscale runtime state. Run the connection manager security and runtime preparation, or run %s login.\\n' "
                f"{tailscale_wrapper} >&2\n"
                "  exit 75\n"
                "fi\n"
                "sidecar_backend_state=\"$(printf '%s\\n' \"$sidecar_status_json\" | "
                "sed -n 's/.*\"BackendState\"[[:space:]]*:[[:space:]]*\"\\([^\"]*\\)\".*/\\1/p' | head -n1)\"\n"
                "sidecar_backend_state_lower=\"$(printf '%s\\n' \"$sidecar_backend_state\" | tr '[:upper:]' '[:lower:]')\"\n"
                "if [[ $sidecar_backend_state_lower != running ]]; then\n"
                "  printf 'Tailscale runtime login is required (state: %s). Run the connection manager security and runtime preparation, or run %s login.\\n' "
                '"${sidecar_backend_state:-unknown}" '
                f"{tailscale_wrapper} >&2\n"
                "  exit 75\n"
                "fi\n"
            )
        runtime_network_guard = runtime_sidecar_guard + (
            f"{shlex.quote(str(self.state.bin_path / 'elesim-net'))} "
            "configuration-check >/dev/null\n"
            f"{shlex.quote(str(self.state.bin_path / 'elesim-net'))} "
            "namespace-check >/dev/null\n"
        )
        source_revision = os.environ.get("ELESIM_SOURCE_REVISION", "").strip() or None
        runtime_snapshot = self.container_root / "runtime-snapshot"
        release_images = {
            role: self._image_name(role)
            for role in self.state.roles
        }
        wrappers: dict[str, tuple[str, bool]] = {
            "elesim-build": (f"{command} build", False),
            "elesim-setup": (
                f"{command} run --rm --build tools elesim-setup "
                f"--state {shlex.quote(str(self.state_path))}",
                False,
            ),
        }
        for name, (body, requires_provisioning) in wrappers.items():
            scoped_instance_remove = ""
            if name == "elesim-setup" and self._scoped_namespace:
                scoped_instance_remove = (
                    "if [[ ${1:-} == instance && ${2:-} == remove ]]; then\n"
                    "  instance_remove_system=\n"
                    "  if (( $# == 4 )) && [[ $3 == --system ]]; then\n"
                    "    instance_remove_system=$4\n"
                    "  elif (( $# == 3 )) && [[ $3 == --system=* ]]; then\n"
                    "    instance_remove_system=${3#--system=}\n"
                    "  else\n"
                    "    printf 'usage: elesim-setup instance remove --system <system>\\n' >&2\n"
                    "    exit 64\n"
                    "  fi\n"
                    "  if [[ ! $instance_remove_system =~ ^[a-z][a-z0-9_]{0,62}$ ]]; then\n"
                    "    printf 'Invalid system ID: %s\\n' \"$instance_remove_system\" >&2\n"
                    "    exit 64\n"
                    "  fi\n"
                    f"  exec {shlex.quote(str(self.state.bin_path / 'elesim-instance'))} \"$instance_remove_system\" remove\n"
                    "fi\n"
                )
            write_executable(
                self.state.bin_path / name,
                "#!/usr/bin/env bash\nset -euo pipefail\n"
                + (
                    application_guard + runtime_network_guard
                    if requires_provisioning
                    else ""
                )
                + guard
                + scoped_instance_remove
                + (f"if (( $# == 0 )); then set -- {shlex.join(self.state.roles)}; fi\n"
                   if name == "elesim-build" and self._scoped_namespace else "")
                + "exec "
                + body
                + ' "$@"\n',
            )
        if self._scoped_namespace:
            # A scoped install has no implicit system.  InstanceRuntime writes
            # exact lifecycle wrappers below ``instances/<system>/bin`` after
            # registration; the public dispatcher is the only normal path.
            write_executable(
                self.state.bin_path / "elesim-instance",
                _scoped_instance_dispatcher(
                    prefix=self.state.prefix_path,
                    state_path=self.state_path,
                    install_uuid=self._install_uuid,
                    project=self._compose_project,
                    docker_context=self.state.container_network.docker_context,
                    docker_engine_id=self.state.container_network.docker_engine_id,
                ),
            )
            # Connection-manager registration is a host-owned, file-only
            # handoff.  The manager never receives the Docker socket; its
            # short-lived host helper invokes this exact wrapper instead.
            write_executable(
                self.state.bin_path / "elesim-register",
                "#!/usr/bin/env bash\nset -euo pipefail\n"
                + guard
                + f"exec {command} run --rm --no-deps tools elesim-setup "
                f"--state {shlex.quote(str(self.state_path))} instance \"$@\"\n",
            )
            scoped_refusal = _scoped_lifecycle_refusal(
                instance_command=str(self.state.bin_path / "elesim-instance")
            )
            for lifecycle_name in ("elesim-logs", "elesim-status"):
                content = scoped_refusal
                if lifecycle_name == "elesim-status":
                    content = content.replace(
                        "set -euo pipefail\n",
                        "set -euo pipefail\n" + render_gpu_probe(),
                        1,
                    )
                write_executable(self.state.bin_path / lifecycle_name, content)
        else:
            write_executable(
                self.state.bin_path / "elesim-up",
                _runtime_up_wrapper(
                    compose=compose,
                    compose_wrapper=compose_wrapper,
                    # Compose operations use elesim-compose; direct fingerprint
                    # inspection/removal also needs the pinned daemon guard.
                    launch_guard=application_guard + runtime_network_guard,
                    has_sim="sim" in self.state.roles,
                    runtime_roles=self.state.roles,
                    state_path=self.state_path,
                    viewer_state=viewer_state,
                    viewer_user=viewer_user,
                    runtime_uid=os.getuid(),
                    runtime_gpu_mode=self.state.compute.gpu_mode,
                    runtime_install_uuid=self._install_uuid,
                    runtime_image_fingerprints=tuple(
                        (self._image_name(role), self._image_fingerprints[role])
                        for role in self.state.roles
                    ),
                    # Validate ownership before changing X11 ACLs as well as
                    # before fingerprint inspection and Compose operations.
                    guard=guard,
                ),
            )
        if self.state.developer_attachment.enabled:
            write_executable(
                self.state.bin_path / "elesim-dev",
                developer_wrapper(
                    guard=guard, compose_command=command,
                    compose_directory=self.container_root,
                    container=self._infra_container_name("dev"),
                    image=self._image_name("dev"), install_uuid=self._install_uuid,
                    fingerprint=self._image_fingerprints["dev"],
                    image_project=self._compose_project if self._scoped_namespace else None,
                ),
            )
        if viewer_state is not None:
            write_executable(
                self.state.bin_path / "elesim-viewer-cleanup",
                _viewer_cleanup_wrapper(
                    viewer_state,
                    xhost_user=viewer_user,
                ),
            )
        # ``elesim-net show`` is consumed as a machine-readable JSON document
        # by the connection manager.  Compose's ``run --build`` writes build
        # progress to stdout before the tool starts, which corrupts that
        # contract.  Build quietly as a separate command, then leave the
        # one-off container's stdout exclusively to ``elesim-net``. Runtime
        # readiness invokes ``doctor`` immediately after ``elesim-up`` has
        # already built the tools image; avoid rebuilding it for every host
        # probe while retaining the fallback for a manual first invocation.
        identity_payload: dict[str, object] = {
            "schema_version": 1,
            "install_uuid": self._install_uuid,
            "project": self._compose_project,
        }
        if self._install_name:
            # The UUID/project pair remains the authenticated enrollment
            # identity.  The readable name is only a display hint for remote
            # connection-manager clients (and is optional for legacy installs).
            identity_payload["install_name"] = self._install_name
        write_executable(
            self.state.bin_path / "elesim-net",
            "#!/usr/bin/env bash\nset -euo pipefail\n"
            # This is a bounded, read-only identity handshake.  Keep it ahead
            # of the Docker guard so a remote manager can enroll/verify the
            # installation without touching Docker or mutable runtime state.
            + "if [[ ${1:-} == identity ]]; then\n"
            + "  if (( $# != 1 )); then printf '%s\\n' 'identity accepts no options' >&2; exit 64; fi\n"
            + "  printf '%s\\n' "
            + shlex.quote(
                json.dumps(
                    identity_payload,
                    separators=(",", ":"),
                    sort_keys=True,
                )
            )
            + "\n  exit 0\n"
            + "fi\n"
            # Scoped installations have no install-wide network configuration
            # surface.  In particular, a legacy connection manager must not
            # be able to route ``configure``/``restore-snapshot`` to this
            # install and rewrite its DDS/TURN state.  Scoped lifecycle uses
            # instance registration plus namespace checks instead.
            + (
                "if [[ ${1:-} == configure || ${1:-} == restore-snapshot ]]; then\n"
                "  printf '%s\\n' 'Install-wide elesim-net changes are unavailable for a scoped installation.' >&2\n"
                "  exit 78\n"
                "fi\n"
                if self._scoped_namespace
                else ""
            )
            # A scoped connection manager selects a release independently on
            # every deployment unit.  Keep this query read-only and emit the
            # still-installed manifest bodies; the manager re-validates the
            # content-addressed key before using one.
            + "if [[ ${1:-} == releases ]]; then\n"
            + "  if (( $# != 1 )); then printf '%s\\n' 'releases accepts no options' >&2; exit 64; fi\n"
            + "  exec env PYTHONPATH="
            + shlex.quote(str(self.state.prefix_path / "maintenance"))
            + " PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1"
            + " python3 -B -S -c "
            + shlex.quote(
                "import json, sys; from pathlib import Path; "
                "from elesim_setup.image_cleanup import recorded_available_releases; "
                "print(json.dumps([value.to_dict() for value in "
                "recorded_available_releases(Path(sys.argv[1]))], "
                "sort_keys=True, separators=(',', ':')))"
            )
            + " "
            + shlex.quote(str(self.state.prefix_path))
            + "\n"
            + "fi\n"
            + guard
            + _docker_backend_diagnostic()
            + "net_service=tools\n"
            + (
                "case ${1:-} in\n"
                "  namespace-check|runtime-preflight|doctor) net_service=runtime-tools ;;\n"
                "esac\n"
                if self.state.container_network.uses_tailscale_sidecar
                else ""
            )
            # Scoped runtime preflight/readiness may read only the selected
            # instance's state/security/configuration. The sidecar's
            # runtime-tools service intentionally does not mount the whole
            # installation, so add one exact read-only instance mount for the
            # validated system argument. Direct-host tools already mount the
            # install prefix and need no extra bind.
            + "doctor_instance_system=\n"
            + "doctor_instance_role=\n"
            + "doctor_instance_root=\n"
            + "if [[ ${1:-} == doctor || ${1:-} == runtime-preflight ]]; then\n"
            + "  doctor_args=(\"$@\")\n"
            + "  doctor_arg_index=1\n"
            + "  while (( doctor_arg_index < $# )); do\n"
            + "    doctor_arg_value=${doctor_args[$doctor_arg_index]}\n"
            + "    case $doctor_arg_value in\n"
            + "      --instance-system)\n"
            + "        (( doctor_arg_index + 1 < $# )) || { printf '%s\\n' 'doctor --instance-system requires a value' >&2; exit 64; }\n"
            + "        doctor_instance_system=${doctor_args[$((doctor_arg_index + 1))]}\n"
            + "        doctor_arg_index=$((doctor_arg_index + 2))\n"
            + "        continue\n"
            + "        ;;\n"
            + "      --instance-system=*) doctor_instance_system=${doctor_arg_value#*=} ;;\n"
            + "      --instance-role)\n"
            + "        (( doctor_arg_index + 1 < $# )) || { printf '%s\\n' 'doctor --instance-role requires a value' >&2; exit 64; }\n"
            + "        doctor_instance_role=${doctor_args[$((doctor_arg_index + 1))]}\n"
            + "        doctor_arg_index=$((doctor_arg_index + 2))\n"
            + "        continue\n"
            + "        ;;\n"
            + "      --instance-role=*) doctor_instance_role=${doctor_arg_value#*=} ;;\n"
            + "    esac\n"
            + "    doctor_arg_index=$((doctor_arg_index + 1))\n"
            + "  done\n"
            + "  if [[ -n $doctor_instance_system ]]; then\n"
            + "    [[ $doctor_instance_system =~ ^[a-z][a-z0-9_]{0,62}$ ]] || { printf '%s\\n' 'doctor instance system is invalid' >&2; exit 64; }\n"
            + "    [[ -z $doctor_instance_role || $doctor_instance_role == pilot || $doctor_instance_role == sim || $doctor_instance_role == ui ]] || { printf '%s\\n' 'doctor instance role is invalid' >&2; exit 64; }\n"
            + (
                "    if [[ $net_service == runtime-tools ]]; then\n"
                + f"      doctor_instance_root={shlex.quote(str(self.state.prefix_path))}/instances/$doctor_instance_system\n"
                + "      [[ -d $doctor_instance_root && ! -L $doctor_instance_root ]] || { printf '%s\\n' 'scoped doctor instance root is unavailable' >&2; exit 78; }\n"
                + "    fi\n"
                if self.state.container_network.uses_tailscale_sidecar
                else ""
            )
            + "  fi\n"
            + "  if [[ $net_service == runtime-tools && ${1:-} == runtime-preflight && -z $doctor_instance_system ]]; then printf '%s\\n' 'sidecar runtime-preflight requires --instance-system' >&2; exit 64; fi\n"
            + "fi\n"
            + "if [[ ${1:-} == runtime-preflight && -n $doctor_instance_system ]]; then\n"
            + f"  runtime_instance_root={shlex.quote(str(self.state.prefix_path))}/instances/$doctor_instance_system\n"
            + "  for runtime_scope_path in "
            + shlex.quote(str(self.state.prefix_path / "instances"))
            + " "
            + shlex.quote(str(self.state.bin_path / "elesim-instance"))
            + " \"$runtime_instance_root\" \"$runtime_instance_root/state.json\" \"$runtime_instance_root/bin\""
            + " \"$runtime_instance_root/bin/up\" \"$runtime_instance_root/bin/down\""
            + " \"$runtime_instance_root/bin/status\" \"$runtime_instance_root/bin/logs\" "
            + shlex.quote(str(self.state.prefix_path / "containers" / "compose.instances.yaml"))
            + "; do\n"
            + "    [[ ! -L $runtime_scope_path && -e $runtime_scope_path ]] || { printf '%s\\n' 'scoped runtime path is missing or a symlink' >&2; exit 78; }\n"
            + "  done\n"
            + "  for runtime_wrapper in \"$runtime_instance_root/bin/up\" \"$runtime_instance_root/bin/down\" \"$runtime_instance_root/bin/status\" \"$runtime_instance_root/bin/logs\" "
            + shlex.quote(str(self.state.bin_path / "elesim-instance"))
            + "; do\n"
            + "    [[ -x $runtime_wrapper ]] || { printf '%s\\n' 'scoped runtime wrapper is not executable' >&2; exit 78; }\n"
            + "  done\n"
            + "fi\n"
            + f"expected_tools_build_fingerprint={shlex.quote(self._image_fingerprints['tools'])}\n"
            + f"expected_tools_install_uuid={shlex.quote(self._install_uuid)}\n"
            + "tools_image_fingerprint=\"$(docker image inspect "
            + shlex.quote(self._image_name("tools"))
            + " --format '{{if .Config.Labels}}{{index .Config.Labels \"io.elesim.build_fingerprint\"}}{{end}}' 2>/dev/null || true)\"\n"
            + "needs_tools_build=1\n"
            + "if [[ ${ELESIM_UP_NO_BUILD:-0} == 1 || $tools_image_fingerprint == \"$expected_tools_build_fingerprint\" ]]; then\n"
            + "  needs_tools_build=0\n"
            + "fi\n"
            + "tools_previous_image_id=\"\"\n"
            + "if [[ $needs_tools_build == 1 ]]; then\n"
            + f"  tools_previous_image_id=\"$(docker image inspect {shlex.quote(self._image_name('tools'))} --format '{{.Id}}' 2>/dev/null || true)\"\n"
            + f"  {command} build --quiet tools >/dev/null\n"
            + "  if [[ -n $tools_previous_image_id ]]; then\n"
            + "    tools_image_tags=\"$(docker image inspect \"$tools_previous_image_id\" --format '{{range .RepoTags}}{{println .}}{{end}}' 2>/dev/null || true)\"\n"
            + "    tools_real_image_tags=\"${tools_image_tags//<none>:<none>/}\"\n"
            + "    tools_image_install_uuid=\"$(docker image inspect \"$tools_previous_image_id\" --format '{{if .Config.Labels}}{{index .Config.Labels \"io.elesim.install_uuid\"}}{{end}}' 2>/dev/null || true)\"\n"
            + "    if [[ ! $tools_real_image_tags =~ [^[:space:]] && $tools_image_install_uuid == \"$expected_tools_install_uuid\" ]] && [[ -z \"$(docker ps -aq --filter \"ancestor=$tools_previous_image_id\" 2>/dev/null || true)\" ]]; then\n"
            + "      docker image rm \"$tools_previous_image_id\" >/dev/null || printf '[elesim-net] Failed to remove the previous tools image: %s\\n' \"$tools_previous_image_id\" >&2\n"
            + "    fi\n"
            + "  fi\n"
            + "fi\n"
            # ``docker compose run`` has a ``--build`` opt-in, but no
            # ``--no-build`` switch.  The tools image was already checked and
            # built above, so keep the one-shot invocation build-free simply by
            # omitting that unsupported flag.  Passing it here makes remote
            # ``elesim-net show`` fail before the command reaches the tool.
            + "if [[ -n $doctor_instance_root ]]; then\n"
            + f"  exec {command} run --rm -T --volume \"$doctor_instance_root:$doctor_instance_root:ro\" \"$net_service\" elesim-net "
            + f"--state {shlex.quote(str(self.state_path))}"
            + ' "$@"\n'
            + "fi\n"
            + f"exec {command} run --rm -T \"$net_service\" elesim-net "
            + f"--state {shlex.quote(str(self.state_path))}"
            + ' "$@"\n',
        )
        managed_services = (*self.state.roles,)
        if self.state.turn.managed:
            managed_services = (*managed_services, "coturn")
        log_aliases = {
            self._container_name(role): self._container_name(role)
            for role in self.state.roles
        }
        if self.state.turn.managed:
            coturn = self._infra_container_name("coturn")
            log_aliases[coturn] = coturn
        tailscale_services = (*managed_services, "runtime-tools")
        if not self._scoped_namespace:
            write_executable(
                self.state.bin_path / "elesim-logs",
                _runtime_logs_wrapper(
                    compose=compose,
                    logs_root=self.state.prefix_path / "logs",
                    services=managed_services,
                    archive_enabled=self.state.runtime_text_logs.enabled,
                    guard=guard,
                    project=self._compose_project,
                    log_aliases=log_aliases,
                ),
            )
            write_executable(
                self.state.bin_path / "elesim-down",
                _runtime_down_wrapper(
                    compose=compose,
                    logs_root=self.state.prefix_path / "logs",
                    services=managed_services,
                    archive_enabled=self.state.runtime_text_logs.enabled,
                    guard=guard,
                    viewer_state=viewer_state,
                    viewer_user=viewer_user,
                    infrastructure_services=(
                        ("tailscale",)
                        if self.state.container_network.uses_tailscale_sidecar
                        else ()
                    ),
                    project=self._compose_project,
                    instance_scoped=False,
                    manager_container=self._infra_container_name("manager"),
                ),
            )
        status_services = [
            (role, self._container_name(role)) for role in self.state.roles
        ]
        if self.state.turn.managed:
            status_services.append(("coturn", self._infra_container_name("coturn")))
        if self.state.container_network.uses_tailscale_sidecar:
            status_services.append(("tailscale", self._infra_container_name("tailscale")))
        if self.state.developer_attachment.enabled:
            status_services.append(("dev", self._infra_container_name("dev")))
        if not self._scoped_namespace:
            write_executable(
                self.state.bin_path / "elesim-status",
                render_compose_status_wrapper(
                    compose=compose,
                    project=self._compose_project,
                    services=status_services,
                    guard=guard,
                    sim_container=(
                        self._container_name("sim")
                        if "sim" in self.state.roles
                        else None
                    ),
                    tailscale_container=(
                        self._infra_container_name("tailscale")
                        if self.state.container_network.uses_tailscale_sidecar
                        else None
                    ),
                ),
            )
        if self.state.container_network.uses_tailscale_sidecar:
            write_executable(
                self.state.bin_path / "elesim-tailscale",
                _tailscale_wrapper(
                    compose=compose,
                    compose_wrapper=compose_wrapper,
                    guard=guard,
                    hostname=self.state.container_network.tailscale_hostname,
                    state_file=self.state.prefix_path / "secrets/tailscale/tailscaled.state",
                    services=tailscale_services,
                    scoped=self._scoped_namespace,
                ),
            )
        write_executable(
            self.state.bin_path / "elesim-connections",
            _manager_wrapper(
                compose=compose,
                compose_wrapper=compose_wrapper,
                tools_image=(self._image_name("tools"), self._image_fingerprints["tools"]),
                state_path=self.state.prefix_path / "connections/topology.json",
                authority_root=self.state.prefix_path / "authority",
                local_install_root=self.state.prefix_path,
                local_bin_dir=self.state.bin_path,
                maintenance_root=self.state.prefix_path / "maintenance",
                install_uuid=self._install_uuid,
                guard=guard,
                container_network_mode=self.state.container_network.mode,
                gpu_mode=self.state.compute.gpu_mode,
                gpu_device=self.state.compute.gpu_device,
                project=self._compose_project,
                manager_container=self._infra_container_name("manager"),
                scoped_systems=self._scoped_namespace,
                docker_context=self.state.container_network.docker_context,
                docker_engine_id=self.state.container_network.docker_engine_id,
            ),
        )
        write_executable(
            self.state.bin_path / "elesim-update",
            render_update_wrapper(
                build_progress=True,
                cleanup_images=True,
                prefix=self.state.prefix_path,
                state_path=self.state_path,
                compose=compose,
                compose_wrapper=compose_wrapper,
                build_services=(
                    *self.state.roles,
                    "tools",
                    *(("dev",) if self.state.developer_attachment.enabled else ()),
                ),
                build_image_specs={
                    role: (self._image_name(role), self._image_fingerprints[role])
                    for role in (
                        *self.state.roles,
                        "tools",
                        *(("dev",) if self.state.developer_attachment.enabled else ()),
                    )
                },
                preamble=guard,
                repository=self.state.source_repository,
                ref=self.state.source_ref,
                runtime_uid=os.getuid(),
                install_uuid=self._install_uuid,
                install_name=self._install_name,
                project=self._compose_project,
                # A scoped release may still point at an older image ID after
                # a rebuild.  Keep its history until an explicit,
                # reference-aware release GC exists; legacy :local updates
                # only clean known previous non-dev image IDs after rebuilding.
                owned_images=(
                    ()
                    if self._scoped_namespace
                    else (
                        *(self._image_name(role) for role in self.state.roles),
                        self._image_name("tools"),
                    )
                ),
                runtime_snapshot=(runtime_snapshot if self._scoped_namespace else None),
                # The update command refreshes source before building. Resolve
                # the bootstrap-authenticated revision at invocation time so
                # an old wrapper cannot publish a new image set under its
                # previous release revision.
                source_revision=None,
                publish_roles=(self.state.roles if self._scoped_namespace else ()),
            ),
        )
        if self._scoped_namespace:
            release_script = (
                render_release_wrapper(
                    build_progress=True,
                    cleanup_images=True,
                    prefix=self.state.prefix_path,
                    state_path=self.state_path,
                    compose=compose,
                    compose_wrapper=compose_wrapper,
                    build_services=(*self.state.roles, "tools"),
                    build_image_specs={
                        role: (self._image_name(role), self._image_fingerprints[role])
                        for role in (*self.state.roles, "tools")
                    },
                    preamble=guard,
                    source_revision=source_revision,
                    runtime_snapshot=runtime_snapshot,
                    install_uuid=self._install_uuid,
                    release_images=tuple(release_images[role] for role in self.state.roles),
                    install_name=self._install_name,
                    project=self._compose_project,
                    runtime_uid=os.getuid(),
                )
                if source_revision is not None
                else (
                    "#!/usr/bin/env bash\nset -euo pipefail\n"
                    "printf '%s\\n' 'No bootstrap-authenticated source revision is available for this install.' >&2\n"
                    "printf '%s\\n' 'Run elesim-update to fetch, build, and publish an authenticated release.' >&2\n"
                    "exit 64\n"
                )
            )
            write_executable(
                self.state.bin_path / "elesim-release",
                release_script,
            )

    def _wrapper_paths(self, *, include_uninstaller: bool = False) -> tuple[Path, ...]:
        names = [
            "elesim",
            "elesim-build",
            "elesim-logs",
            "elesim-status",
            "elesim-setup",
            "elesim-net",
            "elesim-connections",
            "elesim-update",
            "elesim-compose",
        ]
        if self.state.container_network.uses_tailscale_sidecar:
            names.append("elesim-tailscale")
        if {"sim", "ui"}.intersection(self.state.roles):
            names.append("elesim-viewer-cleanup")
        if self.state.developer_attachment.enabled:
            names.append("elesim-dev")
        if self._scoped_namespace:
            names.append("elesim-instance")
            names.append("elesim-register")
            names.append("elesim-release")
        if not self._scoped_namespace:
            names.extend(("elesim-up", "elesim-down"))
        if include_uninstaller:
            names.append("elesim-uninstall")
        return tuple(self.state.bin_path / name for name in names)

    def _dds_environment(
        self,
        role: str,
        *,
        enclave_override: bool = False,
        keystore_override: Path | None = None,
        enclave_override_value: str | None = None,
    ) -> dict[str, object]:
        interface = str(self.state.dds.interface).strip()
        if interface.casefold() in {"automatic", "auto", "-"}:
            interface = ""
        environment: dict[str, object] = {
            "PYTHONUNBUFFERED": "1",
            "ELESIM_SYSTEM_ID": self.state.dds.system_id,
            "ELESIM_DDS_DISCOVERY_MODE": self.state.dds.discovery_mode,
            "ELESIM_DDS_STATIC_PEERS": ",".join(self.state.dds.static_peers),
            "ELESIM_DDS_NETWORK_INTERFACE": interface,
            "ELESIM_DDS_SECURITY_PROFILE": self.state.dds.security_profile,
            "ELESIM_DDS_VENDOR_CONFIG": "/opt/elesim/config/cyclonedds.xml",
            "ROS_DOMAIN_ID": str(self.state.dds.domain_id),
            "RMW_IMPLEMENTATION": self.state.dds.rmw_implementation,
            "ROS_LOCALHOST_ONLY": "0",
            "CYCLONEDDS_URI": "file:///opt/elesim/config/cyclonedds.xml",
        }
        if self.state.dds.security_profile == "sros2":
            environment.update(
                {
                    "ROS_SECURITY_ENABLE": "true",
                    "ROS_SECURITY_STRATEGY": "Enforce",
                    "ROS_SECURITY_KEYSTORE": str(
                        keystore_override
                        if keystore_override is not None
                        else app_keystore_path(self.state, role)
                    ),
                    "ELESIM_DDS_ENCLAVE": (
                        enclave_override_value
                        if enclave_override_value is not None
                        else dds_enclave(self.state, role)
                    ),
                }
            )
            if enclave_override:
                environment["ROS_SECURITY_ENCLAVE_OVERRIDE"] = dds_enclave(
                    self.state,
                    role,
                )
        else:
            # ``refresh_compose_dds_environment`` merges this dict into the
            # generated manifest, so a key omitted here keeps whatever the
            # previous profile wrote.  Switching sros2 -> trusted-network has
            # to clear the SROS2 values explicitly or the runtime check in
            # ``network.require_generated_dds_configuration`` rejects the start
            # with a stale ROS_SECURITY_STRATEGY.
            environment.update(
                {
                    "ROS_SECURITY_ENABLE": "false",
                    "ROS_SECURITY_STRATEGY": "",
                    "ROS_SECURITY_KEYSTORE": "",
                    "ELESIM_DDS_ENCLAVE": "",
                }
            )
        return environment

    def _prepare_turn_secret(self) -> None:
        if self.state.turn.mode == "external":
            if "sim" not in self.state.roles:
                return
            raw_credentials = self.state.turn.credential_file.strip()
            if not raw_credentials:
                raise ValueError(
                    "external TURN on Sim requires a credential file"
                )
            credentials = _resolve_non_symlink_path(
                Path(raw_credentials), name="TURN credential path"
            )
            _chmod_private_file(credentials, "external TURN credential")
            return
        if not self.state.turn.managed:
            return
        raw_secret = self.state.turn.secret_file.strip()
        if not raw_secret:
            raise ValueError("managed Coturn requires a TURN secret file")
        secret = _resolve_non_symlink_path(
            Path(raw_secret), name="TURN secret path"
        )
        if secret.exists():
            if secret.is_symlink() or not secret.is_file():
                raise ValueError(f"TURN secret path is not a regular file: {secret}")
            _chmod_private_file(secret, "managed TURN secret")
            payload = secret.read_bytes()
            if not payload.strip() or len(payload) > 4096:
                raise ValueError("TURN secret must contain 1..4096 non-whitespace bytes")
            return
        secret.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=secret.parent,
            prefix=f".{secret.name}.",
            delete=False,
        ) as handle:
            handle.write(secrets.token_urlsafe(48) + "\n")
            temporary = Path(handle.name)
        _chmod_private_file(temporary, "managed TURN secret")
        os.replace(temporary, secret)

    def _prepare_tailscale_state(self) -> None:
        settings = self.state.container_network
        if not settings.uses_tailscale_sidecar:
            return
        state_path = settings.tailscale_state_path
        if state_path is None:
            raise ValueError("Tailscale sidecar state directory is missing")
        secrets_root = self.state.prefix_path / "secrets"
        if os.path.lexists(secrets_root):
            metadata = os.lstat(secrets_root)
            if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISDIR(metadata.st_mode):
                raise ValueError(
                    "Tailscale state path must be a real directory: "
                    f"{secrets_root}"
                )
        else:
            secrets_root.mkdir(mode=0o700)
        try:
            secrets_fd = os.open(
                secrets_root,
                os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
            )
        except OSError as exc:
            raise ValueError(
                f"Cannot safely open the Tailscale state path: {secrets_root}"
            ) from exc
        try:
            try:
                os.fchmod(secrets_fd, 0o700)
            except OSError as exc:
                raise PermissionError(
                    f"Cannot set permissions on the Tailscale secrets root: {secrets_root}"
                ) from exc
            try:
                child_metadata = os.stat(
                    "tailscale",
                    dir_fd=secrets_fd,
                    follow_symlinks=False,
                )
            except FileNotFoundError:
                os.mkdir("tailscale", mode=0o700, dir_fd=secrets_fd)
                child_metadata = os.stat(
                    "tailscale",
                    dir_fd=secrets_fd,
                    follow_symlinks=False,
                )
            if stat.S_ISLNK(child_metadata.st_mode) or not stat.S_ISDIR(
                child_metadata.st_mode
            ):
                raise ValueError(
                    f"Tailscale state path must be a real directory: {state_path}"
                )
            try:
                state_fd = os.open(
                    "tailscale",
                    os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                    dir_fd=secrets_fd,
                )
            except OSError as exc:
                raise ValueError(
                    f"Cannot safely open the Tailscale state path: {state_path}"
                ) from exc
            try:
                try:
                    os.fchmod(state_fd, 0o700)
                except OSError as exc:
                    raise PermissionError(
                        f"Cannot set permissions on the Tailscale state directory: {state_path}"
                    ) from exc
            finally:
                os.close(state_fd)
        finally:
            os.close(secrets_fd)

    def _validate_external_turn_credentials(self) -> None:
        if (
            self.state.turn.mode != "external"
            or "sim" not in self.state.roles
        ):
            return
        credentials = self.state.turn.credential_path
        if credentials is None:
            raise ValueError(
                "external TURN on Sim requires a credential file"
            )
        validate_external_turn_credentials(
            credentials,
            urls=self.state.network.turn_urls,
        )


def _entrypoint(role: str) -> str:
    commands = {
        "pilot": (
            "elesim-pilot --config /opt/elesim/config/config.yaml "
            "--runtime-config /opt/elesim/config/runtime.installed.yaml"
        ),
        "ui": "elesim-ui --config /opt/elesim/config/installed.yaml",
        "sim": (
            "elesim-sim --config /opt/elesim/config/app.installed.yaml "
            "--runtime-config /opt/elesim/config/runtime.installed.yaml"
        ),
    }
    try:
        command = commands[role]
    except KeyError as exc:
        raise ValueError(f"unsupported container role: {role}") from exc
    if role == "sim":
        command = (
            'if [[ ${GALLIUM_DRIVER:-} == d3d12 && -d /usr/lib/wsl/lib ]]; then\n'
            '  export LD_LIBRARY_PATH="/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"\n'
            'fi\n'
            "viewer_preflight_only=0\n"
            "if [[ ${1:-} == --elesim-viewer-preflight ]]; then\n"
            "  (( $# == 1 )) || { printf 'Sim Viewer preflight accepts no arguments.\\n' >&2; exit 64; }\n"
            "  viewer_preflight_only=1\n"
            "  shift\n"
            "fi\n"
            "sim_args=()\n"
            'if [[ ${ELESIM_SIM_VIEWER:-} == "1" ]]; then\n'
            "  if ! python3 -c 'from pyglet.window import Window; "
            "window = Window(width=1, height=1, visible=False); "
            "window.switch_to(); window.close()'; then\n"
            "    printf 'Sim container cannot open the X11/GL context for DISPLAY: %s\\n' \"${DISPLAY:-unset}\" >&2\n"
            "    exit 69\n"
            "  fi\n"
            "  if (( viewer_preflight_only )); then\n"
            "    exit 0\n"
            "  fi\n"
            "  sim_args+=(--viewer)\n"
            "elif (( viewer_preflight_only )); then\n"
            "  printf 'Sim Viewer preflight requires ELESIM_SIM_VIEWER=1.\\n' >&2\n"
            "  exit 64\n"
            "fi\n"
            "exec "
            + commands[role]
            + ' "${sim_args[@]}" "$@"\n'
        )
    elif role == "ui":
        command = (
            "if [[ ${1:-} == --elesim-ui-preflight ]]; then\n"
            "  (( $# == 1 )) || { printf 'UI preflight accepts no arguments.\\n' >&2; exit 64; }\n"
            "  exec python3 -m elesim_ui.graphics\n"
            "fi\n"
            + "exec " + commands[role] + ' "$@"\n'
        )
    else:
        command = "exec " + commands[role] + ' "$@"\n'
    return (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "set +u\n"
        "source /opt/ros/humble/setup.bash\n"
        "source /opt/elesim/ros/install/setup.bash\n"
        "set -u\n"
        + command
    )


def _chmod_private_file(path: Path, label: str) -> None:
    """Apply a secret-file mode with an actionable ownership error."""

    try:
        path.chmod(0o600)
    except OSError as exc:
        raise PermissionError(
            f"Cannot set permissions on {label}. "
            f"Ensure the installation owner can write the file: {path}"
        ) from exc


def _reset_generated_context(context: Path) -> None:
    """Replace one generated Docker context without following a link."""

    if not os.path.lexists(context):
        return
    metadata = os.lstat(context)
    if stat.S_ISLNK(metadata.st_mode):
        raise ValueError(f"generated image context must not be a symlink: {context}")
    if not stat.S_ISDIR(metadata.st_mode):
        raise ValueError(f"generated image context must be a directory: {context}")
    try:
        shutil.rmtree(context)
    except PermissionError as exc:
        raise PermissionError(
            "Permission denied while replacing the existing image context. "
            f"To preserve the root-owned context, rerun the installation as a regular user: {context}"
        ) from exc


def _reject_symlinked_ancestors(path: Path) -> None:
    for current in (path, *path.parents):
        if current.is_symlink():
            raise ValueError(f"UI rendering policy contains a symlink: {current}")


def _reject_source_symlinks(source: Path) -> None:
    """Reject source links before ``copytree`` can follow them externally."""

    if source.is_symlink():
        raise ValueError(f"installation source must not be a symlink: {source}")
    for directory, names, files in os.walk(source, followlinks=False):
        for name in (*names, *files):
            path = Path(directory) / name
            if path.is_symlink():
                raise ValueError(
                    "Symlinks are not allowed inside the installation source image context: "
                    f"{path}"
                )


def _copy_source_tree(source: Path, destination: Path, *, ignore_config: bool = False) -> None:
    ignored = {"__pycache__", ".pytest_cache", "build", "dist"}
    source_root = source.resolve()
    _reject_source_symlinks(source)

    def ignore(directory: str, names: list[str]) -> set[str]:
        matches = {
            name
            for name in names
            if name in ignored or name.endswith((".pyc", ".egg-info"))
        }
        # Deployment config is mounted separately at runtime.  Only omit that
        # top-level directory; packages such as elesim_sim/config are
        # application code and must remain in the install context.
        if Path(directory).resolve() == source_root:
            matches.add("tests")
            if ignore_config:
                matches.add("config")
        return matches

    shutil.copytree(source, destination, ignore=ignore)


def _copy_tree(source: Path, destination: Path) -> None:
    if not source.is_dir():
        raise FileNotFoundError(source)
    _reject_source_symlinks(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, destination, dirs_exist_ok=True)


def _docker_backend_guard(settings: ContainerNetworkSettings) -> str:
    """Pin every generated lifecycle command to the installed Docker daemon."""

    context = settings.docker_context.strip()
    engine_id = settings.docker_engine_id.strip()
    if not context and not engine_id:
        # Pre-v9 installations are migrated without inventing a daemon pin.
        return ""
    if not context or not engine_id:
        raise ValueError("Docker context and engine ID must be pinned together")
    return (
        f"expected_docker_context={shlex.quote(context)}\n"
        f"expected_docker_engine_id={shlex.quote(engine_id)}\n"
        "unset DOCKER_HOST\n"
        "export DOCKER_CONTEXT=\"$expected_docker_context\"\n"
        "actual_docker_engine_id=\n"
        "_elesim_engine_probe=()\n"
        "if command -v timeout >/dev/null 2>&1; then _elesim_engine_probe=(timeout -k 2 10); fi\n"
        "for _docker_guard_attempt in {1..5}; do\n"
        "  if candidate_docker_engine_id=\"$(\"${_elesim_engine_probe[@]}\" docker info --format '{{.ID}}' 2>/dev/null)\" && [[ -n $candidate_docker_engine_id ]]; then\n"
        "    actual_docker_engine_id=$candidate_docker_engine_id\n"
        "    break\n"
        "  fi\n"
        "  sleep 0.2\n"
        "done\n"
        "if [[ -z $actual_docker_engine_id ]]; then\n"
        "  printf 'Unable to connect to the Docker daemon pinned for this installation: context=%s\\n' \"$expected_docker_context\" >&2\n"
        "  printf 'Check daemon availability and socket access with: docker --context %q info\\n' \"$expected_docker_context\" >&2\n"
        "  if [[ -n ${WSL_DISTRO_NAME:-} ]] && command -v docker.exe >/dev/null; then\n"
        "    printf 'For Docker Desktop, check docker.exe desktop status and WSL integration. If stopped, run docker.exe desktop start and retry.\\n' >&2\n"
        "  fi\n"
        "  exit 78\n"
        "fi\n"
        "if [[ $actual_docker_engine_id != \"$expected_docker_engine_id\" ]]; then\n"
        "  printf 'The current Docker daemon differs from the one pinned for this installation.\\n' >&2\n"
        "  printf '  expected: context=%s engine=%s\\n' \"$expected_docker_context\" \"$expected_docker_engine_id\" >&2\n"
        "  printf '  actual:   context=%s engine=%s\\n' \"$DOCKER_CONTEXT\" \"${actual_docker_engine_id:-unknown}\" >&2\n"
        "  printf '  A daemon reset/recreation requires an explicit reinstall or ownership recovery; automatic rebind is disabled.\\n' >&2\n"
        "  exit 78\n"
        "fi\n"
    )


def _docker_backend_diagnostic() -> str:
    """Render a read-only Docker backend report for namespace checks.

    Docker Desktop and a native Engine expose the same CLI, so the actual
    interface probe remains authoritative.  This diagnostic makes the
    selected daemon/context visible when that probe fails, without changing a
    user's global Docker context or attempting to install/stop Docker.
    """

    return (
        "if [[ ${1:-} == namespace-check ]]; then\n"
        "  docker_backend_name=\"$(docker info --format '{{.Name}}' 2>/dev/null || true)\"\n"
        "  docker_context_name=\"$(docker context show 2>/dev/null || true)\"\n"
        "  docker_backend_kind=native\n"
        "  if [[ $docker_backend_name == docker-desktop || $docker_context_name == desktop-linux ]]; then\n"
        "    docker_backend_kind=docker-desktop\n"
        "  fi\n"
        "  if [[ -n $docker_backend_name || -n $docker_context_name ]]; then\n"
        "    printf '[elesim-net] Docker backend: %s (name=%s context=%s)\\n' \"$docker_backend_kind\" \"${docker_backend_name:-unknown}\" \"${docker_context_name:-unknown}\" >&2\n"
        "  else\n"
        "    printf '[elesim-net] Docker backend could not be inspected with the current Docker CLI.\\n' >&2\n"
        "  fi\n"
        "fi\n"
    )


def _scoped_lifecycle_refusal(*, instance_command: str) -> str:
    """Render the intentionally inert lifecycle commands for scoped installs.

    A scoped installation has no implicit/global system.  Its generated
    ``compose.yaml`` is an installation/build and manager context, not an
    operator runtime graph; starting it from a generic wrapper would create
    services which have never been registered in ``instances/``.  Keep the
    historical command names present for discoverability, but make their
    refusal deterministic and Docker-free.
    """

    return (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "printf '%s\\n' 'This scoped installation has no global runtime. Use elesim-instance <system> <up|down|logs|status> for a registered system.' >&2\n"
        "printf 'Example: %s alpha up\\n' "
        + shlex.quote(instance_command)
        + " >&2\n"
        "exit 64\n"
    )


def _scoped_instance_dispatcher(
    *,
    prefix: Path,
    state_path: Path | None = None,
    install_uuid: str = "",
    project: str = "",
    docker_context: str = "",
    docker_engine_id: str = "",
) -> str:
    """Render the host dispatcher for one registered system instance.

    The dispatcher intentionally performs only lexical/path checks.  The
    generated per-instance wrapper remains responsible for Docker ownership,
    backend pinning, and exact service selection.  Rejecting absent or linked
    state/wrapper paths here prevents an arbitrary directory from becoming a
    lifecycle target through the public operator command.
    """

    selected_project = project or (project_name(install_uuid) if install_uuid else "")
    root = shlex.quote(str(prefix / "instances"))
    return (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "umask 077\n"
        "usage() { printf 'Usage: elesim-instance <system> <up|down|logs|status|role|remove|cleanup-images> [options]\\n       elesim-instance --list [--json]\\n' >&2; exit 64; }\n"
        "if [[ ${1:-} == --list ]]; then\n"
        "  shift\n"
        "  for list_option in \"$@\"; do\n"
        "    case $list_option in --json|-h|--help) ;; *) usage ;; esac\n"
        "  done\n"
        + f"  cd -- {shlex.quote(str(prefix / 'maintenance'))}\n"
        +
        "  exec env PYTHONNOUSERSITE=1 "
        + f"PYTHONPATH={shlex.quote(str(prefix / 'maintenance'))} "
        + "python3 -B -S -m elesim_setup.instance_listing --prefix "
        + shlex.quote(str(prefix)) + ' "$@"\n'
        + "fi\n"
        "if (( $# < 2 )); then usage; fi\n"
        "if [[ $1 == --system=* ]]; then\n"
        "  (( $# >= 2 )) || usage\n"
        "  instance_system=${1#--system=}\n"
        "  instance_action=$2\n"
        "  shift 2\n"
        "elif [[ $1 == --system ]]; then\n"
        "  (( $# >= 3 )) || usage\n"
        "  instance_system=$2\n"
        "  instance_action=$3\n"
        "  shift 3\n"
        "else\n"
        "  instance_system=$1\n"
        "  instance_action=$2\n"
        "  shift 2\n"
        "fi\n"
        "if [[ ! $instance_system =~ ^[a-z][a-z0-9_]{0,62}$ ]]; then\n"
        "  printf 'System ID is invalid: %s\\n' \"$instance_system\" >&2\n"
        "  exit 64\n"
        "fi\n"
        "case $instance_action in\n"
        "  up|down|logs|status|role|remove|cleanup-images) ;;\n"
        "  *) printf 'Unsupported instance action: %s\\n' \"$instance_action\" >&2; exit 64 ;;\n"
        "esac\n"
        f"instance_registry={root}\n"
        "instance_root=$instance_registry/$instance_system\n"
        "instance_state=$instance_root/state.json\n"
        "instance_wrapper=$instance_root/bin/$instance_action\n"
        "reject_symlink_path() {\n"
        "  local instance_path=$1\n"
        "  while [[ $instance_path != / && -n $instance_path ]]; do\n"
        "    if [[ -L $instance_path ]]; then\n"
        "      printf 'Instance path contains a symlink; aborting: %s\\n' \"$instance_path\" >&2\n"
        "      exit 78\n"
        "    fi\n"
        "    instance_path=${instance_path%/*}\n"
        "  done\n"
        "}\n"
        "for instance_path in \"$instance_registry\" \"$instance_root\" \"$instance_state\" \"$instance_root/bin\" \"$instance_wrapper\"; do\n"
        "  reject_symlink_path \"$instance_path\"\n"
        "done\n"
        "if [[ ! -d $instance_root || ! -f $instance_state ]]; then\n"
        "  printf 'Unregistered instance: %s\\n' \"$instance_system\" >&2\n"
        "  printf 'Register the release instance first.\\n' >&2\n"
        "  exit 3\n"
        "fi\n"
        "if [[ $(stat -c %s -- \"$instance_state\" 2>/dev/null || printf 0) -gt 1048576 ]]; then\n"
        "  printf 'Instance state exceeds the maximum allowed size: %s\n' \"$instance_state\" >&2\n"
        "  exit 78\n"
        "fi\n"
        "registered_system=$(python3 -B -S -c 'import json,sys; value=json.load(open(sys.argv[1], encoding=\"utf-8\")); print(value.get(\"system_id\", \"\") if isinstance(value, dict) else \"\")' \"$instance_state\" 2>/dev/null) || {\n"
        "  printf 'Unable to validate instance state: %s\n' \"$instance_state\" >&2\n"
        "  exit 78\n"
        "}\n"
        "if [[ $registered_system != \"$instance_system\" ]]; then\n"
        "  printf 'Instance directory and state system ID differ: %s\n' \"$instance_system\" >&2\n"
        "  exit 78\n"
        "fi\n"
        + (
            "if [[ $instance_action == remove ]]; then\n"
            + (
                f"  if [[ ! -f {shlex.quote(str(prefix / 'maintenance' / 'elesim_setup' / 'instance_remove.py'))} ]]; then\n"
                "    printf 'host instance removal bundle is unavailable.\\n' >&2; exit 78\n"
                "  fi\n"
                "  env PYTHONPATH="
                + shlex.quote(str(prefix / "maintenance"))
                + " PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 python3 -B -S -m elesim_setup.instance_remove"
                + " --prefix " + shlex.quote(str(prefix))
                + " --state " + shlex.quote(str(state_path))
                + " --system-id \"$instance_system\""
                + " --install-uuid " + shlex.quote(install_uuid)
                + " --project " + shlex.quote(selected_project)
                + " --docker-context " + shlex.quote(docker_context)
                + " --docker-engine-id " + shlex.quote(docker_engine_id)
                + " --compose " + shlex.quote(str(prefix / "containers" / "compose.yaml"))
                + " \"$@\"\n"
                + f"  PYTHONPATH={shlex.quote(str(prefix / 'maintenance'))} PYTHONNOUSERSITE=1 python3 -B -S -m elesim_setup.image_cleanup --prefix {shlex.quote(str(prefix))} >&2 || echo 'Instance removed; release cleanup is pending.' >&2\n"
                + "  exit 0\n"
                if state_path is not None and install_uuid and docker_context and docker_engine_id
                else "  printf 'host instance removal is not configured for this installation.\\n' >&2; exit 78\n"
            )
            + "fi\n"
            + (
                'if [[ $instance_action == cleanup-images ]]; then\n'
                '  (( $# == 0 )) || usage\n'
                f'  exec env PYTHONNOUSERSITE=1 PYTHONPATH={shlex.quote(str(prefix / "maintenance"))} '
                f'python3 -B -S -m elesim_setup.image_cleanup --prefix {shlex.quote(str(prefix))}\n'
                'fi\n'
                if state_path is not None and install_uuid and docker_context and docker_engine_id
                else ""
            )
            + "if [[ ! -x $instance_wrapper ]]; then\n"
            + "  printf 'Registered instance wrapper is missing: %s\\n' \"$instance_system\" >&2; exit 3\n"
            + "fi\n"
            + (
                'if [[ $instance_action == up ]]; then\n'
                '  if [[ ${1:-} == --defer-image-cleanup ]]; then\n'
                '    (( $# == 1 )) || usage\n'
                '    exec "$instance_wrapper" --no-build\n'
                '  fi\n'
                '  "$instance_wrapper" "$@"\n'
                '  if [[ ${1:-} == --preflight ]]; then exit 0; fi\n'
                f'  PYTHONNOUSERSITE=1 PYTHONPATH={shlex.quote(str(prefix / "maintenance"))} python3 -B -S -m elesim_setup.image_cleanup '
                f'--prefix {shlex.quote(str(prefix))}\n'
                '  exit 0\n'
                'fi\n'
                if state_path is not None and install_uuid and docker_context and docker_engine_id
                else ""
            )
            + 'if [[ $instance_action == down ]]; then export COMPOSE_PROGRESS=quiet; fi\n'
            + "exec \"$instance_wrapper\" \"$@\"\n"
        )
    )


def _manager_wrapper(
    *,
    compose: Path,
    compose_wrapper: Path,
    tools_image: tuple[str, str],
    state_path: Path,
    authority_root: Path,
    local_install_root: Path,
    local_bin_dir: Path,
    maintenance_root: Path,
    install_uuid: str,
    guard: str,
    container_network_mode: str,
    gpu_mode: str,
    gpu_device: str,
    project: str = GENERAL_COMPOSE_PROJECT,
    manager_container: str = "elesim-manager",
    scoped_systems: bool = False,
    docker_context: str = "",
    docker_engine_id: str = "",
) -> str:
    if container_network_mode not in {"direct-host", "tailscale-sidecar"}:
        raise ValueError(
            f"unsupported container network mode: {container_network_mode!r}"
        )
    if gpu_mode not in {"inherit", "specific", "cpu"}:
        raise ValueError(f"unsupported GPU mode: {gpu_mode!r}")
    if gpu_mode == "specific" and not gpu_device:
        raise ValueError("specific GPU mode requires a GPU device")
    if gpu_mode != "specific" and gpu_device:
        raise ValueError("GPU device is only valid for specific GPU mode")
    if scoped_systems and project == GENERAL_COMPOSE_PROJECT:
        raise ValueError("scoped connection workspaces require an install-scoped Compose project")
    image_name, fingerprint = tools_image
    image_identity_format = (
        '{{if .Config.Labels}}{{index .Config.Labels "io.elesim.install_uuid"}}|'
        '{{index .Config.Labels "io.elesim.build_fingerprint"}}|'
        '{{index .Config.Labels "com.docker.compose.project"}}{{end}}'
    )
    manager_identity = manager_lifecycle_fragment(
        install_uuid,
        container_name=manager_container,
        container_name_variable=("manager_container" if scoped_systems else None),
    )
    if scoped_systems:
        # System IDs are validated again by the application.  This shell
        # boundary only accepts the same lower-case ROS-safe alphabet before
        # using the value in a path and Docker name.  The install UUID makes
        # names unique across installations; the exact system suffix makes
        # concurrent workspaces within one installation distinct. An unbound
        # editor uses a private invocation identity, not a runtime system ID.
        install_scope = install_uuid.replace("-", "")
        scoped_setup = (
            "manager_system=\n"
            "manager_system_given=0\n"
            "manager_args=()\n"
            "manager_input=(\"$@\")\n"
            "for ((manager_index=0; manager_index<${#manager_input[@]}; manager_index++)); do\n"
            "  manager_arg=\"${manager_input[$manager_index]}\"\n"
            "  case \"$manager_arg\" in\n"
            "    --system=*)\n"
            "      if (( manager_system_given )); then printf 'connection manager --system may be specified only once.\\n' >&2; exit 2; fi\n"
            "      manager_system_given=1\n"
            "      manager_system=\"${manager_arg#--system=}\"\n"
            "      ;;\n"
            "    --system)\n"
            "      if (( manager_index + 1 >= ${#manager_input[@]} )); then printf 'connection manager --system value is missing.\\n' >&2; exit 2; fi\n"
            "      manager_index=$((manager_index + 1))\n"
            "      if (( manager_system_given )); then printf 'connection manager --system may be specified only once.\\n' >&2; exit 2; fi\n"
            "      manager_system_given=1\n"
            "      manager_system=\"${manager_input[$manager_index]}\"\n"
            "      ;;\n"
            "    *) manager_args+=(\"$manager_arg\") ;;\n"
            "  esac\n"
            "done\n"
            "if (( manager_system_given )) && [[ ! $manager_system =~ ^[a-z][a-z0-9_]{0,62}$ ]]; then\n"
            "  printf 'connection manager --system must be a lowercase system ID: %s\\n' \"$manager_system\" >&2\n"
            "  exit 2\n"
            "fi\n"
            "manager_workspace_args=()\n"
            "manager_helper_system=$manager_system\n"
            "if (( manager_system_given )); then\n"
            "  manager_workspace_args=(--expected-system-id \"$manager_system\")\n"
            "else\n"
            "  manager_system=editor_$(python3 -c 'import secrets; print(secrets.token_hex(12))')\n"
            "  manager_helper_system='*'\n"
            f"  manager_workspace_args=(--workspace-root {shlex.quote(str(local_install_root / 'connections'))})\n"
            "fi\n"
            f"manager_container=elesim-{install_scope}-manager-$manager_system\n"
            f"manager_state_path={shlex.quote(str(local_install_root))}/connections/$manager_system/topology.json\n"
        )
        manager_args_init = ""
        manager_lifecycle = manager_identity
        forwarded_args = '"${manager_args[@]}"'
        state_argument = '"$manager_state_path"'
        expected_system_argument = ' "${manager_workspace_args[@]}"'
    else:
        scoped_setup = ""
        manager_args_init = 'manager_args=("$@")\n'
        manager_lifecycle = manager_identity
        forwarded_args = '"${manager_args[@]}"'
        state_argument = shlex.quote(str(state_path))
        expected_system_argument = ""
    manager_name_argument = (
        '"$manager_container"' if scoped_systems else shlex.quote(manager_container)
    )
    if scoped_systems:
        # ``manager_system`` is validated by ``scoped_setup`` immediately
        # before this fragment.  Quote the install UUID as data and hash the
        # two values in the wrapper so every invocation derives the same
        # endpoint without putting the system ID in an unquoted shell word.
        manager_port_init = (
            "manager_port_digest=\"$(printf '%s:%s' "
            + shlex.quote(install_uuid)
            + " \"$manager_system\" | sha256sum)\"\n"
            "manager_port=$(("
            + str(SCOPED_MANAGER_PORT_BASE)
            + " + (16#${manager_port_digest:0:8} % "
            + str(SCOPED_MANAGER_PORT_SPAN)
            + ")))\n"
            # The digest gives each install/system a repeatable starting
            # point, but host-loopback publication is still a shared resource
            # across prefixes.  Probe forward when another install (or a
            # stale manager) already owns the candidate port.  Docker remains
            # the final arbiter at launch, so this is intentionally only a
            # collision avoidance hint; explicit --port is never rewritten.
            "manager_port_explicit=0\n"
        )
    else:
        # Legacy installs retain their historical fixed GUI port.  Initialize
        # the shared parser flag so the scoped-only collision probe cannot
        # trip ``set -u`` when this wrapper is invoked without ``--port``.
        manager_port_init = "manager_port=8766\nmanager_port_explicit=1\n"
    manager_ownership = ""
    if scoped_systems:
        manager_ownership = (
            "PYTHONPATH="
            + shlex.quote(str(maintenance_root))
            + " PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 python3 -B -S -m elesim_setup.manager_ownership "
            + "--manifest "
            + shlex.quote(str(local_install_root / "install-ownership.json"))
            + " --install-uuid "
            + shlex.quote(install_uuid)
            + " --project "
            + shlex.quote(project)
            + " --system-id \"$manager_system\" --docker-context "
            + shlex.quote(docker_context)
            + " --docker-engine-id "
            + shlex.quote(docker_engine_id)
            + "\n"
        )
    tailscale_hint = (
        "tailscale_interface=\"$(ip -o link show 2>/dev/null | awk -F': ' '$2 ~ /^tailscale[0-9]+$/ {print $2; exit}')\"\n"
        "tailscale_address=\"\"\n"
        "if [[ -n $tailscale_interface ]]; then\n"
        "  tailscale_address=\"$(ip -4 -o addr show dev \"$tailscale_interface\" 2>/dev/null | awk '{print $4}' | cut -d/ -f1 | head -n1)\"\n"
        "fi\n"
        if container_network_mode == "direct-host"
        else "tailscale_interface=\n" "tailscale_address=\n"
    )
    return (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        + guard
        + scoped_setup
        + manager_lifecycle
        + "manager_compose_args=(-p "
        + shlex.quote(project)
        + " -f "
        + shlex.quote(str(compose))
        + ")\n"
        + manager_port_init
        + manager_args_init
        + "manager_args_without_port=()\n"
        + "for ((manager_index=0; manager_index<${#manager_args[@]}; manager_index++)); do\n"
        "  case \"${manager_args[$manager_index]}\" in\n"
        "    --port=*) manager_port=\"${manager_args[$manager_index]#--port=}\"; manager_port_explicit=1 ;;\n"
        "    --port)\n"
        "      if (( manager_index + 1 >= ${#manager_args[@]} )); then\n"
        "        printf 'connection manager --port value is missing.\\n' >&2\n"
        "        exit 2\n"
        "      fi\n"
        "      manager_index=$((manager_index + 1))\n"
        "      manager_port=\"${manager_args[$manager_index]}\"\n"
        "      manager_port_explicit=1\n"
        "      ;;\n"
        "    *) manager_args_without_port+=(\"${manager_args[$manager_index]}\") ;;\n"
        "  esac\n"
        "done\n"
        "manager_args=(\"${manager_args_without_port[@]}\")\n"
        "if (( manager_port_explicit == 0 )); then\n"
        "  manager_port_attempts=0\n"
        "  while (exec 3<>\"/dev/tcp/127.0.0.1/$manager_port\") >/dev/null 2>&1; do\n"
        "    (( manager_port_attempts += 1 ))\n"
        "    if (( manager_port_attempts >= 16384 || manager_port >= 65535 )); then\n"
        "      printf 'Unable to obtain a loopback port for the connection manager.\n' >&2\n"
        "      exit 98\n"
        "    fi\n"
        "    (( manager_port += 1 ))\n"
        "  done\n"
        "fi\n"
        "if [[ ! $manager_port =~ ^[0-9]+$ || $manager_port -lt 1 || $manager_port -gt 65535 ]]; then\n"
        "  printf 'Invalid connection manager port: %s\\n' \"$manager_port\" >&2\n"
        "  exit 2\n"
        "fi\n"
        # Always give the container the exact port that was published on the
        # host.  Appending this canonical option also makes an explicit
        # ``--port`` override win over the application parser's default.
        "manager_args+=(--port \"$manager_port\")\n"
        "manager_args+=(--host 0.0.0.0)\n"
        + tailscale_hint
        + "manager_options=()\n"
        "manager_options+=( -e ELESIM_CONNECTION_PUBLISHED=1 )\n"
        "manager_options+=( -e ELESIM_INSTALL_GPU_MODE="
        + shlex.quote(gpu_mode)
        + " )\n"
        "manager_options+=( -e ELESIM_INSTALL_GPU_DEVICE="
        + shlex.quote(gpu_device)
        + " )\n"
        "manager_options+=( -e ELESIM_CONTAINER_NETWORK_MODE="
        + shlex.quote(container_network_mode)
        + " )\n"
        "manager_options+=( -e \"ELESIM_TAILSCALE_ADDRESS=$tailscale_address\" )\n"
        "manager_options+=( -e \"ELESIM_TAILSCALE_INTERFACE=$tailscale_interface\" )\n"
        + host_helper_fragment(
            maintenance_root=maintenance_root,
            compose_argument=shlex.quote(str(compose)),
            bin_dir_argument=shlex.quote(str(local_bin_dir)),
            project=project,
            instance_system_argument='"$manager_helper_system"' if scoped_systems else "",
        )
        + "if [[ -n ${SSH_AUTH_SOCK:-} && -S $SSH_AUTH_SOCK ]]; then\n"
        "  manager_options+=(\n"
        "    -e \"SSH_AUTH_SOCK=$SSH_AUTH_SOCK\"\n"
        "    -v \"$SSH_AUTH_SOCK:$SSH_AUTH_SOCK\"\n"
        "  )\n"
        "fi\n"
        + manager_ownership
        + "manager_build_flags=()\n"
        + f"manager_image_identity=\"$(docker image inspect --format {shlex.quote(image_identity_format)} "
        + f"{shlex.quote(image_name)} 2>/dev/null || true)\"\n"
        + f"if [[ $manager_image_identity != {shlex.quote(f'{install_uuid}|{fingerprint}|{project}')} ]]; then\n"
        + "  manager_build_flags=(--build)\n"
        + "fi\n"
        + "manager_started=1\n"
        "set +e\n"
        + shlex.quote(str(compose_wrapper))
        + " \"${manager_compose_args[@]}\" run --rm \"${manager_build_flags[@]}\" --name "
        + manager_name_argument
        + " --label io.elesim.manager_invocation=\"$manager_invocation_token\" --publish "
        + '"127.0.0.1:${manager_port}:${manager_port}" '
        + '"${manager_options[@]}" manager elesim-connections --state '
        + state_argument
        + expected_system_argument
        + " --authority-root "
        + shlex.quote(str(authority_root))
        + " --local-install-root "
        + shlex.quote(str(local_install_root))
        + " --local-bin-dir "
        + shlex.quote(str(local_bin_dir))
        + " " + forwarded_args + "\n"
        + "manager_status=$?\n"
        + "exit \"$manager_status\"\n"
    )


_TAILSCALE_START_CASE = r'''
  start)
    if (( $# != 1 )); then
      printf 'Usage: elesim-tailscale start\n' >&2
      exit 64
    fi
    existing_id="$("${tailscale_compose[@]}" ps -a -q tailscale)"
    if [[ -n $existing_id ]]; then
      "${tailscale_compose[@]}" start tailscale
    else
      "${tailscale_compose[@]}" up -d --no-deps --pull never tailscale
    fi
    for recovery in 0 1; do
      backend_state=
      for _attempt in {1..60}; do
        status_json="$("${tailscale_compose[@]}" exec -T tailscale tailscale --socket=/tmp/tailscaled.sock status --json 2>/dev/null || true)"
        backend_state="$(printf '%s\n' "$status_json" | sed -n 's/.*"BackendState"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' | head -n1 | tr '[:upper:]' '[:lower:]')"
        case $backend_state in
          running) exit 0 ;;
          needslogin|nostate) break ;;
        esac
        sleep 0.25
      done
      # Desktop can restore the container before its WSL bind is available.
      # Repair only the proven empty-view case, once, with no live consumers.
      if (( recovery == 0 )) && [[ -n $tailscale_state_file && -f $tailscale_state_file && ! -L $tailscale_state_file ]]; then
        # The daemon's private state may belong to a remapped container UID.
        # Comparing metadata must not require reading it or relaxing its mode.
        host_bytes="$(stat -c %s -- "$tailscale_state_file")"
        visible_bytes="$("${tailscale_compose[@]}" exec -T tailscale stat -c %s /var/lib/tailscale/tailscaled.state 2>/dev/null || true)"
        if [[ $host_bytes =~ ^[[:space:]]*[0-9]+[[:space:]]*$ && $visible_bytes =~ ^[0-9]+$ ]] && (( host_bytes > 2 && visible_bytes <= 2 )); then
          sidecar_id="$("${tailscale_compose[@]}" ps -q tailscale)"
          [[ $sidecar_id =~ ^[0-9a-f]{64}$ ]] || exit 75
          running_ids="$(docker ps -q --no-trunc)"
          if [[ -n $running_ids ]]; then
            mapfile -t live_ids <<<"$running_ids"
            namespaces="$(docker inspect --format '{{.HostConfig.NetworkMode}}' "${live_ids[@]}")"
            while IFS= read -r namespace; do
              if [[ $namespace == "container:$sidecar_id" ]]; then
                printf 'Tailscale state mount is stale, but a runtime is using its namespace. Stop that runtime before retrying.\n' >&2
                exit 75
              fi
            done <<<"$namespaces"
          fi
          printf '[elesim-tailscale] Recovering an empty state mount in the existing sidecar.\n'
          "${tailscale_compose[@]}" restart --no-deps tailscale
          continue
        fi
      fi
      break
    done
    if [[ $backend_state == needslogin || $backend_state == nostate ]]; then
      printf 'Tailscale sidecar login is required. Run elesim-tailscale login first.\n' >&2
    else
      printf 'Tailscale sidecar is not ready (state: %s). Inspect elesim-tailscale status.\n' "${backend_state:-unavailable}" >&2
    fi
    exit 75
    ;;
'''

_TAILSCALE_STATUS_CASE = r'''
  status)
    if (( $# > 2 )) || (( $# == 2 )) && [[ $2 != --json ]]; then
      printf 'Usage: elesim-tailscale status [--json]\n' >&2
      exit 64
    fi
    if status_json="$("${tailscale_compose[@]}" exec -T tailscale tailscale --socket=/tmp/tailscaled.sock status --json 2>/dev/null)"; then
      status_ok=1
    else
      status_ok=0
      if [[ -z $status_json ]] && { ! sidecar_id="$("${tailscale_compose[@]}" ps -q tailscale 2>/dev/null)" || [[ -z $sidecar_id ]]; }; then
        printf '{"BackendState":"Stopped","IPv4":""}\n'
        exit 0
      fi
    fi
    python3 -c '
import ipaddress
import json
import re
import sys

try:
    status = json.load(sys.stdin)
except (ValueError, UnicodeError):
    status = {}
if not isinstance(status, dict):
    status = {}
backend = status.get("BackendState")
if not isinstance(backend, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,63}", backend):
    backend = "Unavailable"
ipv4 = ""
self_status = status.get("Self")
addresses = self_status.get("TailscaleIPs") if isinstance(self_status, dict) else None
if sys.argv[1] == "1" and isinstance(addresses, list):
    for value in addresses:
        if isinstance(value, str):
            try:
                address = ipaddress.IPv4Address(value)
            except ValueError:
                continue
            if not address.is_unspecified and not address.is_loopback:
                ipv4 = str(address)
                break
print(json.dumps({"BackendState": backend, "IPv4": ipv4}, separators=(",", ":")))
' "$status_ok" <<< "$status_json"
    ;;
'''


def _tailscale_wrapper(
    *,
    compose: Path,
    compose_wrapper: Path,
    guard: str,
    hostname: str,
    state_file: Path | None = None,
    services: tuple[str, ...] = (),
    scoped: bool = False,
) -> str:
    """Render the bounded sidecar enrollment/status/update operator surface.

    Services using ``network_mode: service:tailscale`` must be recreated after
    their network namespace provider is replaced.  ``update`` therefore
    snapshots only the selected services that are currently running, pulls the
    official rolling ``stable`` image, recreates the sidecar while those
    services are stopped, and starts that same set again.  The sidecar state
    volume is never replaced and no unrelated Compose service is touched.  It
    deliberately does not run ``tailscale update`` inside the container because
    an in-container mutation is ephemeral and is lost on the next recreation.
    """

    compose_array = (
        "tailscale_compose=("
        + (
            "env ELESIM_SCOPED_COMPOSE_INTERNAL=1 "
            if scoped
            else ""
        )
        + shlex.quote(str(compose_wrapper))
        + " -f "
        + shlex.quote(str(compose))
        + ")\n"
    )
    services_array = (
        "tailscale_runtime_services=("
        + " ".join(shlex.quote(service) for service in services)
        + ")\n"
    )
    return (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        + guard
        + compose_array
        + services_array
        + "tailscale_state_file=" + shlex.quote(str(state_file) if state_file else "") + "\n"
        + "case ${1:-} in\n"
        + _TAILSCALE_START_CASE
        + "  login)\n"
        + "    login_if_needed=0\n"
        + "    if (( $# == 2 )) && [[ $2 == --if-needed ]]; then\n"
        + "      login_if_needed=1\n"
        + "    elif (( $# != 1 )); then\n"
        + "      printf 'Usage: elesim-tailscale login [--if-needed]\\n' >&2\n"
        + "      exit 64\n"
        + "    fi\n"
        + "    \"${tailscale_compose[@]}\" up -d --no-deps tailscale\n"
        + "    sidecar_ready=0\n"
        + "    login_status_json=\n"
        + "    login_backend_state=\n"
        + "    for _attempt in {1..60}; do\n"
        + "      if login_status_json=\"$(\"${tailscale_compose[@]}\" exec -T tailscale "
        + "tailscale --socket=/tmp/tailscaled.sock status --json 2>/dev/null)\"; then\n"
        + "        login_backend_state=\"$(printf '%s\\n' \"$login_status_json\" | "
        + "sed -n 's/.*\"BackendState\"[[:space:]]*:[[:space:]]*\"\\([^\"]*\\)\".*/\\1/p' | head -n1)\"\n"
        + "        login_backend_state_lower=\"$(printf '%s\\n' \"$login_backend_state\" | tr '[:upper:]' '[:lower:]')\"\n"
        + "        case $login_backend_state_lower in\n"
        + "          running|needslogin|nostate) sidecar_ready=1; break ;;\n"
        + "          starting|'') ;;\n"
        + "          *) sidecar_ready=1; break ;;\n"
        + "        esac\n"
        + "      fi\n"
        + "      sleep 0.25\n"
        + "    done\n"
        + "    if (( ! sidecar_ready )); then\n"
        + "      printf 'Tailscale sidecar daemon is not ready.\\n' >&2\n"
        + "      exit 75\n"
        + "    fi\n"
        + "    login_backend_state_lower=\"$(printf '%s\\n' \"$login_backend_state\" | tr '[:upper:]' '[:lower:]')\"\n"
        + "    case $login_backend_state_lower in\n"
        + "      running)\n"
        + "        if (( login_if_needed )); then\n"
        + "          exit 0\n"
        + "        fi\n"
        + "        login_action=(up --force-reauth --hostname="
        + shlex.quote(hostname)
        + ")\n"
        + "        ;;\n"
        + "      needslogin|nostate)\n"
        + "        if (( login_if_needed )); then\n"
        + "          printf 'Tailscale sidecar login is required. Run elesim-tailscale login first.\\n' >&2\n"
        + "          exit 75\n"
        + "        fi\n"
        + "        ;;\n"
        + "      *)\n"
        + "        printf 'Tailscale sidecar is not in a login-capable state: %s\\n' \"${login_backend_state:-unknown}\" >&2\n"
        + "        exit 75\n"
        + "        ;;\n"
        + "    esac\n"
        + "    login_child=\n"
        + "    heartbeat_child=\n"
        + "    login_cleanup() {\n"
        + "      local status=$?\n"
        + "      trap - EXIT TERM INT\n"
        + "      if [[ -n ${heartbeat_child:-} ]]; then\n"
        + "        kill \"$heartbeat_child\" >/dev/null 2>&1 || true\n"
        + "        wait \"$heartbeat_child\" >/dev/null 2>&1 || true\n"
        + "      fi\n"
        + "      if [[ -n ${login_child:-} ]]; then\n"
        + "        kill \"$login_child\" >/dev/null 2>&1 || true\n"
        + "        for _cleanup_attempt in {1..20}; do\n"
        + "          kill -0 \"$login_child\" >/dev/null 2>&1 || break\n"
        + "          sleep 0.1\n"
        + "        done\n"
        + "        kill -KILL \"$login_child\" >/dev/null 2>&1 || true\n"
        + "        wait \"$login_child\" >/dev/null 2>&1 || true\n"
        + "      fi\n"
        + "      exit \"$status\"\n"
        + "    }\n"
        + "    trap login_cleanup EXIT TERM INT\n"
        + "    if [[ -z ${login_action+x} ]]; then\n"
        + "      login_action=(login --hostname="
        + shlex.quote(hostname)
        + ")\n"
        + "    fi\n"
        + "    \"${tailscale_compose[@]}\" exec -T tailscale "
        + "tailscale --socket=/tmp/tailscaled.sock \"${login_action[@]}\" &\n"
        + "    login_child=$!\n"
        + "    last_login_message=\n"
        + "    while kill -0 \"$login_child\" >/dev/null 2>&1; do\n"
        + "      sleep 2 &\n"
        + "      heartbeat_child=$!\n"
        + "      wait \"$heartbeat_child\" || true\n"
        + "      heartbeat_child=\n"
        + "      if kill -0 \"$login_child\" >/dev/null 2>&1; then\n"
        + "        login_wait_message='[elesim-tailscale] Waiting for browser login...'\n"
        + "        if [[ $last_login_message != \"$login_wait_message\" ]]; then\n"
        + "          printf '%s\\n' \"$login_wait_message\" >&2\n"
        + "          last_login_message=$login_wait_message\n"
        + "        fi\n"
        + "      fi\n"
        + "    done\n"
        + "    set +e\n"
        + "    wait \"$login_child\"\n"
        + "    login_status=$?\n"
        + "    set -e\n"
        + "    login_child=\n"
        + "    trap - EXIT TERM INT\n"
        + "    exit \"$login_status\"\n"
        + "    ;;\n"
        + _TAILSCALE_STATUS_CASE
        + "  update)\n"
        + "    if (( $# != 1 )); then\n"
        + "      printf 'Usage: elesim-tailscale update\\n' >&2\n"
        + "      exit 64\n"
        + "    fi\n"
        + "    sidecar_id=\n"
        + "    if ! sidecar_id=\"$(\"${tailscale_compose[@]}\" ps --status running -q tailscale 2>/dev/null)\"; then\n"
        + "      printf 'Unable to determine Tailscale sidecar run state. Check the Docker backend and installation ownership.\\n' >&2\n"
        + "      exit 75\n"
        + "    fi\n"
        + "    sidecar_running=0\n"
        + "    [[ -n $sidecar_id ]] && sidecar_running=1\n"
        + "    previous_version=\n"
        + "    if (( sidecar_running )); then\n"
        + "      previous_version=\"$(\"${tailscale_compose[@]}\" exec -T tailscale tailscale --socket=/tmp/tailscaled.sock version 2>/dev/null | head -n1 || true)\"\n"
        + "    fi\n"
        + "    running_services=()\n"
        + "    for service in \"${tailscale_runtime_services[@]}\"; do\n"
        + "      service_id=\n"
        + "      if ! service_id=\"$(\"${tailscale_compose[@]}\" ps --status running -q \"$service\" 2>/dev/null)\"; then\n"
        + "        printf 'Unable to determine Tailscale namespace service run state: %s\\n' \"$service\" >&2\n"
        + "        exit 75\n"
        + "      fi\n"
        + "      [[ -n $service_id ]] && running_services+=(\"$service\")\n"
        + "    done\n"
        + "    if (( ! sidecar_running && ${#running_services[@]} )); then\n"
        + "      printf 'Cannot update: a namespace service is running without the Tailscale sidecar.\\n' >&2\n"
        + "      exit 75\n"
        + "    fi\n"
        + "    printf '%s\\n' '[elesim-tailscale] Pulling the official stable Tailscale image...'\n"
        + "    \"${tailscale_compose[@]}\" pull tailscale\n"
        + "    if (( sidecar_running )); then\n"
        + "      if (( ${#running_services[@]} )); then\n"
        + "        \"${tailscale_compose[@]}\" stop \"${running_services[@]}\"\n"
        + "      fi\n"
        + "      \"${tailscale_compose[@]}\" up -d --no-build --no-deps --force-recreate tailscale\n"
        + "    else\n"
        + "      \"${tailscale_compose[@]}\" up -d --no-build --no-deps tailscale\n"
        + "    fi\n"
        + "    sidecar_backend_state=\n"
        + "    sidecar_status_json=\n"
        + "    sidecar_ready=0\n"
        + "    for _attempt in {1..60}; do\n"
        + "      if sidecar_status_json=\"$(\"${tailscale_compose[@]}\" exec -T tailscale tailscale --socket=/tmp/tailscaled.sock status --json 2>/dev/null)\"; then\n"
        + "        sidecar_backend_state=\"$(printf '%s\\n' \"$sidecar_status_json\" | sed -n 's/.*\"BackendState\"[[:space:]]*:[[:space:]]*\"\\([^\"]*\\)\".*/\\1/p' | head -n1)\"\n"
        + "        sidecar_backend_state_lower=\"$(printf '%s\\n' \"$sidecar_backend_state\" | tr '[:upper:]' '[:lower:]')\"\n"
        + "        case $sidecar_backend_state_lower in\n"
        + "          running|needslogin|nostate) sidecar_ready=1; break ;;\n"
        + "        esac\n"
        + "      fi\n"
        + "      sleep 0.25\n"
        + "    done\n"
        + "    if (( ! sidecar_ready )); then\n"
        + "      printf 'Tailscale sidecar daemon is not ready after the update.\\n' >&2\n"
        + "      exit 75\n"
        + "    fi\n"
        + "    if (( ${#running_services[@]} )) && [[ $sidecar_backend_state_lower != running ]]; then\n"
        + "      printf 'The existing namespace services were not reconnected because the Tailscale sidecar is not logged in (state: %s). Run elesim-tailscale login first.\\n' \"${sidecar_backend_state:-unknown}\" >&2\n"
        + "      exit 75\n"
        + "    fi\n"
        + "    if (( ${#running_services[@]} )); then\n"
        + "      \"${tailscale_compose[@]}\" up -d --no-build --no-deps \"${running_services[@]}\"\n"
        + "    fi\n"
        + "    current_version=\"$(\"${tailscale_compose[@]}\" exec -T tailscale tailscale --socket=/tmp/tailscaled.sock version 2>/dev/null | head -n1 || true)\"\n"
        + "    if [[ -n $previous_version && $previous_version == \"$current_version\" ]]; then\n"
        + "      printf '[elesim-tailscale] Already using the latest stable version: %s\\n' \"$current_version\"\n"
        + "    else\n"
        + "      printf '[elesim-tailscale] sidecar update completed: %s -> %s\\n' \"${previous_version:-not-running}\" \"${current_version:-unknown}\"\n"
        + "    fi\n"
        + "    printf '%s\\n' '[elesim-tailscale] Reconnected only the namespace services that were already running.'\n"
        + "    ;;\n"
        + "  *)\n"
        + "    printf 'Usage: elesim-tailscale {start|login [--if-needed]|status [--json]|update}\\n' >&2\n"
        + "    exit 64\n"
        + "    ;;\n"
        + "esac\n"
    )


def _viewer_xhost_function(
    state_path: Path,
    *,
    xhost_user: str = "root",
    x11_socket_dir: Path = Path("/tmp/.X11-unix"),
) -> str:
    """Render X11 ACL/session management for the graphical container user."""

    state = shlex.quote(str(state_path))
    user = shlex.quote(str(xhost_user))
    socket_dir = shlex.quote(str(x11_socket_dir))
    # Keep the recovery location independent of the launching shell.  Manager
    # SSH, a later local down, and uninstall do not necessarily share
    # XDG_RUNTIME_DIR; an environment-derived fallback would orphan the ACL.
    fallback_path = state_path.parent.parent / ".runtime-cache/viewer-xhost"
    fallback = shlex.quote(str(fallback_path))
    legacy_name = (
        "viewer-xhost-"
        + hashlib.sha256(str(state_path).encode("utf-8")).hexdigest()[:16]
    )
    legacy_tmp = shlex.quote(f"/tmp/elesim/{legacy_name}")
    return (
        f"viewer_xhost_primary={state}\n"
        f"viewer_xhost_state={state}\n"
        f"viewer_xhost_user={user}\n"
        f"viewer_x11_socket_dir={socket_dir}\n"
        f"viewer_xhost_fallback={fallback}\n"
        "viewer_xhost_runtime_uid=$(id -u)\n"
        f"viewer_xhost_legacy_run=\"/run/user/$viewer_xhost_runtime_uid/elesim/{legacy_name}\"\n"
        f"viewer_xhost_legacy_tmp={legacy_tmp}\n"
        "viewer_xhost_candidates=(\"$viewer_xhost_primary\" \"$viewer_xhost_fallback\" \"$viewer_xhost_legacy_run\" \"$viewer_xhost_legacy_tmp\")\n"
        "if [[ -n ${XDG_RUNTIME_DIR:-} && $XDG_RUNTIME_DIR == /* && -d $XDG_RUNTIME_DIR && ! -L $XDG_RUNTIME_DIR ]] && [[ $(stat -c %u -- \"$XDG_RUNTIME_DIR\" 2>/dev/null || true) == \"$viewer_xhost_runtime_uid\" ]]; then\n"
        f"  viewer_xhost_candidates+=(\"$XDG_RUNTIME_DIR/elesim/{legacy_name}\")\n"
        "fi\n"
        "viewer_xhost_cleanup_on_failure=1\n"
        "viewer_xhost_select_state() {\n"
        "  viewer_xhost_state=$viewer_xhost_primary\n"
        "  local candidate existing\n"
        "  local -a checked=()\n"
        "  for candidate in \"${viewer_xhost_candidates[@]}\"; do\n"
        "    for existing in \"${checked[@]}\"; do\n"
        "      [[ $existing == \"$candidate\" ]] && continue 2\n"
        "    done\n"
        "    checked+=(\"$candidate\")\n"
        "    if [[ -e $candidate || -L $candidate ]]; then\n"
        "      viewer_xhost_state=$candidate\n"
        "      return 0\n"
        "    fi\n"
        "  done\n"
        "  local state_parent=\"${viewer_xhost_state%/*}\"\n"
        "  if [[ -d \"$state_parent\" && ! -w \"$state_parent\" ]]; then\n"
        "    viewer_xhost_state=\"$viewer_xhost_fallback\"\n"
        "    printf 'The existing X11 state path is not writable; using a temporary path: %s\\n' \"$viewer_xhost_state\" >&2\n"
        "  fi\n"
        "}\n"
        "viewer_xhost_select_state\n"
        "viewer_xhost_resolve_session() {\n"
        "  local -a display_candidates=() authority_candidates=()\n"
        "  local candidate existing socket_path socket_name display_number socket_uid\n"
        "  local selected_display selected_authority selected_kind selected_rank\n"
        "  local best_display=\"\" best_authority=\"\" best_rank=99\n"
        "  local viewer_xhost_session_user=\"${ELESIM_VIEWER_USER:-${USER:-$viewer_xhost_user}}\"\n"
        "  local viewer_xhost_session_explicit=0\n"
        "  [[ -n ${ELESIM_VIEWER_USER:-} ]] && viewer_xhost_session_explicit=1\n"
        "  if [[ ! $viewer_xhost_session_user =~ ^[A-Za-z_][A-Za-z0-9_.-]{0,31}$ ]]; then\n"
        "    if (( viewer_xhost_session_explicit )); then\n"
        "      printf 'Cannot determine the Viewer SSH username: %s\\n' \"$viewer_xhost_session_user\" >&2\n"
        "      return 64\n"
        "    fi\n"
        "    viewer_xhost_session_user=viewer\n"
        "  fi\n"
        "  local viewer_xhost_session_uid viewer_xhost_session_home=\"\"\n"
        "  if (( viewer_xhost_session_explicit )); then\n"
        "    viewer_xhost_session_uid=\"$(id -u \"$viewer_xhost_session_user\" 2>/dev/null || true)\"\n"
        "    if [[ ! $viewer_xhost_session_uid =~ ^[0-9]+$ ]]; then\n"
        "      printf 'Viewer SSH user was not found on the host: %s\\n' \"$viewer_xhost_session_user\" >&2\n"
        "      return 64\n"
        "    fi\n"
        "    if command -v getent >/dev/null 2>&1; then\n"
        "      viewer_xhost_session_home=\"$(getent passwd \"$viewer_xhost_session_user\" 2>/dev/null | awk -F: 'NR == 1 { print $6 }')\"\n"
        "    fi\n"
        "  else\n"
        "    # Direct local launches have no topology SSH account. Preserve the\n"
        "    # historical behavior and bind display ownership to this process.\n"
        "    viewer_xhost_session_uid=$viewer_xhost_runtime_uid\n"
        "    viewer_xhost_session_home=\"${HOME:-}\"\n"
        "  fi\n"
        "  viewer_add_display_candidate() {\n"
        "    candidate=$1\n"
        "    [[ -n $candidate ]] || return 0\n"
        "    # The container receives only the host's local Unix socket mount.\n"
        "    # Reject SSH-forwarded/TCP DISPLAY values even if host xhost can\n"
        "    # reach them; that route is not reachable from the runtime namespace.\n"
        "    [[ $candidate =~ ^:([0-9]{1,4})(\\.[0-9]{1,4})?$ ]] || return 0\n"
        "    display_number=${BASH_REMATCH[1]}\n"
        "    candidate=\":$display_number\"\n"
        "    [[ -S \"$viewer_x11_socket_dir/X$display_number\" ]] || return 0\n"
        "    for existing in \"${display_candidates[@]}\"; do\n"
        "      [[ $existing == \"$candidate\" ]] && return 0\n"
        "    done\n"
        "    display_candidates+=(\"$candidate\")\n"
        "  }\n"
        "  viewer_display_is_owned() {\n"
        "    local display=$1\n"
        "    local display_number=${display#:}\n"
        "    display_number=${display_number%%.*}\n"
        "    local socket_path=\"$viewer_x11_socket_dir/X$display_number\"\n"
        "    [[ -S $socket_path ]] || return 1\n"
        "    socket_uid=$(stat -c %u -- \"$socket_path\" 2>/dev/null || true)\n"
        "    [[ $socket_uid == \"$viewer_xhost_session_uid\" ]] && return 0\n"
        "    # A non-target user's socket must never be selected merely because\n"
        "    # an authority file happens to make xhost answer successfully.\n"
        "    # Only root-owned sockets use the authority-based fallback below;\n"
        "    # this prevents a second local user's physical X server from\n"
        "    # receiving the Viewer when multiple sessions share one host.\n"
        "    [[ $socket_uid == 0 ]] || return 1\n"
        "    # Some distributions keep the X socket root-owned even though\n"
        "    # the rootless session's authority belongs to the logged-in user.\n"
        "    # Permit that case only after an owned authority file proves the\n"
        "    # same-user session; never use an empty xhost credential here.\n"
        "    local authority authority_uid\n"
        "    for authority in \"${authority_candidates[@]}\"; do\n"
        "      [[ -n $authority && -f $authority && -r $authority ]] || continue\n"
        "      authority_uid=$(stat -c %u -- \"$authority\" 2>/dev/null || true)\n"
        "      [[ $authority_uid == \"$viewer_xhost_session_uid\" ]] || continue\n"
        "      if XAUTHORITY=\"$authority\" DISPLAY=\"$display\" xhost >/dev/null 2>&1; then\n"
        "        return 0\n"
        "      fi\n"
        "    done\n"
        "    return 1\n"
        "  }\n"
        "  viewer_display_kind() {\n"
        "    local display=$1 authority=${2:-} monitor_output=\"\"\n"
        "    if ! command -v xrandr >/dev/null 2>&1; then\n"
        "      printf 'unknown\\n'\n"
        "      return 0\n"
        "    fi\n"
        "    if [[ -n $authority ]]; then\n"
        "      monitor_output=\"$(XAUTHORITY=\"$authority\" DISPLAY=\"$display\" xrandr --listmonitors 2>/dev/null || true)\"\n"
        "    else\n"
        "      monitor_output=\"$(env -u XAUTHORITY DISPLAY=\"$display\" xrandr --listmonitors 2>/dev/null || true)\"\n"
        "    fi\n"
        "    if grep -Eiq '(^|[^[:alnum:]])(DP|HDMI|DVI|eDP|VGA|LVDS|DisplayPort)(-[[:alnum:]_.]+)?([^[:alnum:]]|$)' <<<\"$monitor_output\"; then\n"
        "      printf 'physical\\n'\n"
        "    elif grep -Eiq '(nxoutput|xrdp|vnc|virtual|dummy|wayland)' <<<\"$monitor_output\"; then\n"
        "      printf 'virtual\\n'\n"
        "    else\n"
        "      printf 'unknown\\n'\n"
        "    fi\n"
        "  }\n"
        "  viewer_display_rank() {\n"
        "    case $1 in\n"
        "      physical) printf '0\\n' ;;\n"
        "      unknown) printf '1\\n' ;;\n"
        "      virtual) printf '2\\n' ;;\n"
        "      *) printf '99\\n' ;;\n"
        "    esac\n"
        "  }\n"
        "  viewer_add_authority_candidate() {\n"
        "    candidate=$1\n"
        "    [[ -n $candidate && -f $candidate && -r $candidate ]] || return 0\n"
        "    local authority_uid\n"
        "    authority_uid=\"$(stat -c %u -- \"$candidate\" 2>/dev/null || true)\"\n"
        "    [[ $authority_uid == \"$viewer_xhost_session_uid\" ]] || return 0\n"
        "    for existing in \"${authority_candidates[@]}\"; do\n"
        "      [[ $existing == \"$candidate\" ]] && return 0\n"
        "    done\n"
        "    authority_candidates+=(\"$candidate\")\n"
        "  }\n"
        "  viewer_add_display_candidate \"${DISPLAY:-}\"\n"
        "  local discovered_displays=0\n"
        "  for socket_path in \"$viewer_x11_socket_dir\"/X*; do\n"
        "    [[ -S $socket_path ]] || continue\n"
        "    socket_name=${socket_path##*/}\n"
        "    [[ $socket_name =~ ^X([0-9]{1,4})$ ]] || continue\n"
        "    viewer_add_display_candidate \":${BASH_REMATCH[1]}\"\n"
        "    discovered_displays=$((discovered_displays + 1))\n"
        "    (( discovered_displays >= 16 )) && break\n"
        "  done\n"
        "  viewer_add_authority_candidate \"${XAUTHORITY:-}\"\n"
        "  if [[ -n $viewer_xhost_session_home ]]; then\n"
        "    viewer_add_authority_candidate \"$viewer_xhost_session_home/.Xauthority\"\n"
        "  fi\n"
        "  viewer_add_authority_candidate \"/run/user/$viewer_xhost_session_uid/gdm/Xauthority\"\n"
        # An empty final candidate asks xhost to use its normal per-user
        # default. This also covers X servers configured for local peer
        # credentials without a cookie file.
        "  authority_candidates+=(\"\")\n"
        "  for selected_display in \"${display_candidates[@]}\"; do\n"
        "    viewer_display_is_owned \"$selected_display\" || continue\n"
        "    local viewer_probe_ok=0\n"
        "    for selected_authority in \"${authority_candidates[@]}\"; do\n"
        "      if [[ -n $selected_authority ]]; then\n"
        "        if XAUTHORITY=\"$selected_authority\" DISPLAY=\"$selected_display\" xhost >/dev/null 2>&1; then\n"
        "          viewer_probe_ok=1\n"
        "          break\n"
        "        fi\n"
        "      elif env -u XAUTHORITY DISPLAY=\"$selected_display\" xhost >/dev/null 2>&1; then\n"
        "        viewer_probe_ok=1\n"
        "        break\n"
        "      fi\n"
        "    done\n"
        "    (( viewer_probe_ok )) || continue\n"
        "    selected_kind=\"$(viewer_display_kind \"$selected_display\" \"$selected_authority\")\"\n"
        "    selected_rank=\"$(viewer_display_rank \"$selected_kind\")\"\n"
        "    if (( selected_rank < best_rank )); then\n"
        "      best_display=$selected_display\n"
        "      best_authority=$selected_authority\n"
        "      best_rank=$selected_rank\n"
        "    fi\n"
        "  done\n"
        "  if [[ -z $best_display ]]; then\n"
        "    printf 'No accessible X11 session is owned by SSH user %s (uid=%s).\\n' \"$viewer_xhost_session_user\" \"$viewer_xhost_session_uid\" >&2\n"
        "    return 64\n"
        "  fi\n"
        "  # Keep the first candidate for an equal-ranked tie.  DISPLAY from\n"
        "  # the SSH user's shell is added first, then local X sockets in\n"
        "  # deterministic order, so multiple sessions never make launch\n"
        "  # fail merely because another user's X server is also present.\n"
        "  export DISPLAY=$best_display\n"
        "  if [[ -n $best_authority ]]; then\n"
        "    export XAUTHORITY=$best_authority\n"
        "  else\n"
        "    unset XAUTHORITY\n"
        "  fi\n"
        "}\n"
        "viewer_xhost_validate_state() {\n"
        "  local checked_state=$1\n"
        "  if [[ ! -f $checked_state || -L $checked_state ]]; then\n"
        "    printf 'EleSim xhost state file is not a regular file: %s\\n' \"$checked_state\" >&2\n"
        "    return 74\n"
        "  fi\n"
        "  local state_mode state_uid state_links state_parent parent_mode parent_uid resolved_parent\n"
        "  if ! state_mode=$(stat -c %a -- \"$checked_state\" 2>/dev/null) || ! state_uid=$(stat -c %u -- \"$checked_state\" 2>/dev/null) || ! state_links=$(stat -c %h -- \"$checked_state\" 2>/dev/null); then\n"
        "    printf 'Unable to inspect EleSim xhost state ownership: %s\\n' \"$checked_state\" >&2\n"
        "    return 74\n"
        "  fi\n"
        "  if [[ $state_uid != \"$viewer_xhost_runtime_uid\" || $state_mode != 600 || $state_links != 1 ]]; then\n"
        "    printf 'EleSim xhost state has unsafe ownership or permissions: %s\\n' \"$checked_state\" >&2\n"
        "    return 74\n"
        "  fi\n"
        "  state_parent=${checked_state%/*}\n"
        "  if [[ ! -d $state_parent || -L $state_parent ]] || ! resolved_parent=$(realpath -e -- \"$state_parent\" 2>/dev/null) || [[ $resolved_parent != \"$state_parent\" ]] || ! parent_mode=$(stat -c %a -- \"$state_parent\" 2>/dev/null) || ! parent_uid=$(stat -c %u -- \"$state_parent\" 2>/dev/null) || [[ $parent_uid != \"$viewer_xhost_runtime_uid\" || $parent_mode != 700 ]]; then\n"
        "    printf 'EleSim xhost state directory has unsafe ownership or permissions: %s\\n' \"$state_parent\" >&2\n"
        "    return 74\n"
        "  fi\n"
        "}\n"
        "viewer_xhost_cleanup_one() {\n"
        "  local cleanup_state=$1\n"
        "  [[ -e $cleanup_state || -L $cleanup_state ]] || return 0\n"
        "  viewer_xhost_validate_state \"$cleanup_state\" || return $?\n"
        "  local saved_display=\"\" saved_xauthority=\"\"\n"
        "  { IFS= read -r saved_display || true; IFS= read -r saved_xauthority || true; } <\"$cleanup_state\"\n"
        "  if [[ -z $saved_display ]]; then\n"
        "    printf 'EleSim xhost state is missing DISPLAY: %s\\n' \"$cleanup_state\" >&2\n"
        "    return 74\n"
        "  fi\n"
        "  if ! command -v xhost >/dev/null 2>&1; then\n"
        "    printf 'The xhost command is unavailable; cannot revoke X11 permissions.\\n' >&2\n"
        "    return 74\n"
        "  fi\n"
        "  local xhost_status=0\n"
        "  if [[ -n $saved_xauthority ]]; then\n"
        "    XAUTHORITY=\"$saved_xauthority\" DISPLAY=\"$saved_display\" xhost -si:localuser:\"$viewer_xhost_user\" >/dev/null 2>&1 || xhost_status=$?\n"
        "  else\n"
        "    env -u XAUTHORITY DISPLAY=\"$saved_display\" xhost -si:localuser:\"$viewer_xhost_user\" >/dev/null 2>&1 || xhost_status=$?\n"
        "  fi\n"
        "  if (( xhost_status != 0 )); then\n"
        "    printf 'Failed to revoke X11 Viewer permissions; run elesim-down again with DISPLAY %s.\\n' \"$saved_display\" >&2\n"
        "    return \"$xhost_status\"\n"
        "  fi\n"
        "  rm -f -- \"$cleanup_state\"\n"
        "}\n"
        "viewer_xhost_discard_duplicate() {\n"
        "  local duplicate_state=$1 preserved_display=$2\n"
        "  [[ -e $duplicate_state || -L $duplicate_state ]] || return 0\n"
        "  viewer_xhost_validate_state \"$duplicate_state\" || return $?\n"
        "  local duplicate_display=\"\" duplicate_authority=\"\"\n"
        "  { IFS= read -r duplicate_display || true; IFS= read -r duplicate_authority || true; } <\"$duplicate_state\"\n"
        "  if [[ -z $duplicate_display ]]; then\n"
        "    printf 'EleSim xhost state is missing DISPLAY: %s\\n' \"$duplicate_state\" >&2\n"
        "    return 74\n"
        "  fi\n"
        "  local duplicate_server=$duplicate_display preserved_server=$preserved_display\n"
        "  if [[ $duplicate_server =~ ^:([0-9]{1,4})(\\.[0-9]{1,4})?$ ]]; then\n"
        "    duplicate_server=\":${BASH_REMATCH[1]}\"\n"
        "  fi\n"
        "  if [[ $preserved_server =~ ^:([0-9]{1,4})(\\.[0-9]{1,4})?$ ]]; then\n"
        "    preserved_server=\":${BASH_REMATCH[1]}\"\n"
        "  fi\n"
        "  if [[ $duplicate_server == \"$preserved_server\" ]]; then\n"
        "    # The X server ACL is per display, not per recovery file.  Keep\n"
        "    # the selected live grant and discard only this duplicate record.\n"
        "    rm -f -- \"$duplicate_state\"\n"
        "  else\n"
        "    viewer_xhost_cleanup_one \"$duplicate_state\"\n"
        "  fi\n"
        "}\n"
        "viewer_xhost_cleanup_except() {\n"
        "  local preserved_state=${1:-} preserved_display=${2:-}\n"
        "  local candidate existing\n"
        "  local -a checked=()\n"
        "  for candidate in \"${viewer_xhost_candidates[@]}\"; do\n"
        "    [[ -n $preserved_state && $candidate == \"$preserved_state\" ]] && continue\n"
        "    for existing in \"${checked[@]}\"; do\n"
        "      [[ $existing == \"$candidate\" ]] && continue 2\n"
        "    done\n"
        "    checked+=(\"$candidate\")\n"
        "    if [[ -n $preserved_state ]]; then\n"
        "      viewer_xhost_discard_duplicate \"$candidate\" \"$preserved_display\" || return $?\n"
        "    else\n"
        "      viewer_xhost_cleanup_one \"$candidate\" || return $?\n"
        "    fi\n"
        "  done\n"
        "}\n"
        "viewer_xhost_cleanup() {\n"
        "  viewer_xhost_cleanup_except || return $?\n"
        "  viewer_xhost_select_state\n"
        "}\n"
        "viewer_xhost_enable() {\n"
        "  if ! command -v xhost >/dev/null 2>&1; then\n"
        "    printf 'The xhost command is unavailable; cannot run --view.\\n' >&2\n"
        "    return 64\n"
        "  fi\n"
        "  viewer_xhost_resolve_session || return $?\n"
        "  local display=$DISPLAY\n"
        "  viewer_xhost_cleanup_on_failure=1\n"
        "  if [[ -e \"$viewer_xhost_state\" || -L \"$viewer_xhost_state\" ]]; then\n"
        "    viewer_xhost_validate_state \"$viewer_xhost_state\" || return $?\n"
        "    if [[ -f \"$viewer_xhost_state\" && ! -L \"$viewer_xhost_state\" ]]; then\n"
        "      local saved_display=\"\" saved_xauthority=\"\" owned_xhost_list=\"\" saved_server current_server\n"
        "      { IFS= read -r saved_display || true; IFS= read -r saved_xauthority || true; } <\"$viewer_xhost_state\"\n"
        "      saved_server=$saved_display\n"
        "      current_server=$display\n"
        "      if [[ $saved_server =~ ^:([0-9]{1,4})(\\.[0-9]{1,4})?$ ]]; then saved_server=\":${BASH_REMATCH[1]}\"; fi\n"
        "      if [[ $current_server =~ ^:([0-9]{1,4})(\\.[0-9]{1,4})?$ ]]; then current_server=\":${BASH_REMATCH[1]}\"; fi\n"
        "      if [[ $saved_server == \"$current_server\" ]] && owned_xhost_list=\"$(xhost 2>/dev/null)\" && grep -Fxq \"SI:localuser:$viewer_xhost_user\" <<<\"$owned_xhost_list\"; then\n"
        "        viewer_xhost_cleanup_except \"$viewer_xhost_state\" \"$display\" || return $?\n"
        "        # A currently running Viewer already owns this exact grant.\n"
        "        # Preserve it if a restart attempt fails so the previous\n"
        "        # container can be resumed by the manager's compensation.\n"
        "        viewer_xhost_cleanup_on_failure=0\n"
        "        return 0\n"
        "      fi\n"
        "    fi\n"
        "    viewer_xhost_cleanup || return $?\n"
        "  fi\n"
        "  local xhost_list=\"\" had_viewer_user=0\n"
        "  if ! xhost_list=\"$(xhost 2>/dev/null)\"; then\n"
        "    printf 'Unable to verify the xhost ACL for DISPLAY: %s\\n' \"$display\" >&2\n"
        "    return 64\n"
        "  fi\n"
        "  if grep -Fxq \"SI:localuser:$viewer_xhost_user\" <<<\"$xhost_list\"; then\n"
        "    had_viewer_user=1\n"
        "  fi\n"
        "  if (( had_viewer_user )); then\n"
        "    # The user already had this ACL before EleSim.  Do not claim or\n"
        "    # later revoke externally owned access.\n"
        "    return 0\n"
        "  fi\n"
        "  # Persist the recovery record before mutating the X server.  If the\n"
        "  # process dies after the grant, elesim-down/manager Stop can still\n"
        "  # revoke it.  A record without a successful grant is harmless: the\n"
        "  # exact xhost removal is idempotent.\n"
        "  local temporary=\"$viewer_xhost_state.tmp.$$\"\n"
        "  if ! mkdir -p -- \"${viewer_xhost_state%/*}\" || ! chmod 0700 -- \"${viewer_xhost_state%/*}\" || ! (umask 077; printf '%s\\n%s\\n' \"$display\" \"${XAUTHORITY:-}\" >\"$temporary\") || ! chmod 0600 -- \"$temporary\" || ! mv -f -- \"$temporary\" \"$viewer_xhost_state\"; then\n"
        "    rm -f -- \"$temporary\"\n"
        "    printf 'Unable to record X11 permissions state: %s\\n' \"$viewer_xhost_state\" >&2\n"
        "    return 74\n"
        "  fi\n"
        "  if ! xhost +si:localuser:\"$viewer_xhost_user\" >/dev/null 2>&1; then\n"
        "    # Keep the recovery record.  Although xhost reported failure, it\n"
        "    # may have mutated the server before disconnecting; a later\n"
        "    # explicit cleanup can safely retry the exact removal.\n"
        "    printf 'Unable to grant X11 Viewer user permissions: %s\\n' \"$display\" >&2\n"
        "    return 64\n"
        "  fi\n"
        "}\n"
    )


def _viewer_cleanup_wrapper(
    state_path: Path,
    *,
    xhost_user: str = "root",
) -> str:
    """Render the exact, Docker-independent cleanup used by manager stops."""

    return (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        + _viewer_xhost_function(state_path, xhost_user=xhost_user)
        + "if (( $# != 0 )); then\n"
        "  printf 'Usage: elesim-viewer-cleanup\\n' >&2\n"
        "  exit 64\n"
        "fi\n"
        "viewer_xhost_cleanup\n"
    )


def _runtime_up_wrapper(
    *,
    compose: Path,
    guard: str,
    launch_guard: str,
    has_sim: bool,
    runtime_roles: Sequence[str],
    state_path: Path,
    compose_wrapper: Path | None = None,
    viewer_state: Path | None = None,
    viewer_user: str = "root",
    viewer_x11_socket_dir: Path = Path("/tmp/.X11-unix"),
    runtime_uid: int | None = None,
    runtime_gpu_mode: str | None = None,
    runtime_install_uuid: str | None = None,
    runtime_image_fingerprints: Sequence[tuple[str, str]] = (),
) -> str:
    """Render the general runtime launcher with an optional Sim Viewer.

    ``--view`` is intentionally a launcher-only switch.  It does not alter
    the installed YAML or security material; it just passes a one-shot
    environment value into the Sim container, whose entrypoint translates it
    to the runtime's ``--viewer`` flag.
    """

    if runtime_gpu_mode is not None and runtime_gpu_mode not in {
        "inherit",
        "specific",
        "cpu",
    }:
        raise ValueError(f"unsupported runtime GPU mode: {runtime_gpu_mode!r}")
    normalized_fingerprints = tuple(
        (str(image).strip(), str(fingerprint).strip())
        for image, fingerprint in runtime_image_fingerprints
    )
    if len({image for image, _ in normalized_fingerprints}) != len(
        normalized_fingerprints
    ):
        raise ValueError("runtime image fingerprints must not contain duplicates")
    for image, fingerprint in normalized_fingerprints:
        if not re.fullmatch(
            r"elesim/[a-z0-9][a-z0-9_.-]{0,127}:(?:local|[0-9a-f]{32}-[0-9a-f]{64}|[a-z]{2,16}(?:_[a-z]{2,16}|[0-9]{0,6})-[a-z]{2,16}(?:_[a-z]{2,16}|[0-9]{0,6}))",
            image,
        ):
            raise ValueError(f"invalid runtime image name: {image!r}")
        if not re.fullmatch(r"[0-9a-f]{64}", fingerprint):
            raise ValueError(f"invalid runtime image fingerprint: {fingerprint!r}")
    if normalized_fingerprints and not str(runtime_install_uuid or "").strip():
        raise ValueError("runtime image fingerprints require runtime_install_uuid")

    command = (
        shlex.quote(str(compose_wrapper))
        if compose_wrapper is not None
        else "docker compose"
    ) + " -f " + shlex.quote(str(compose))
    unsupported = (
        "    printf 'This installation has no Sim role; --view is unavailable.\\n' >&2\n"
        "    exit 64\n"
    )
    view_parse = (
        "view_requested=0\n"
        "no_build_requested=0\n"
        "runtime_cuda_visible_set=0\n"
        "runtime_cuda_visible=\"\"\n"
        "runtime_viewer_user_set=0\n"
        "runtime_viewer_user=\"\"\n"
        "compose_args=()\n"
        "while (($#)); do\n"
        "  case $1 in\n"
        "    --view)\n"
        + (
            "      if (( view_requested )); then\n"
            "        printf 'elesim-up --view may be specified only once.\\n' >&2\n"
            "        exit 64\n"
            "      fi\n"
            "      view_requested=1\n"
            if has_sim
            else unsupported
        )
        + "      shift\n"
        "      ;;\n"
        "    --no-build)\n"
        "      if (( no_build_requested )); then\n"
        "        printf 'elesim-up --no-build may be specified only once.\\n' >&2\n"
        "        exit 64\n"
        "      fi\n"
        "      no_build_requested=1\n"
        "      shift\n"
        "      ;;\n"
        "    --cuda-visible-devices)\n"
        "      (( $# >= 2 )) || { printf 'CUDA_VISIBLE_DEVICES value is missing.\\n' >&2; exit 64; }\n"
        "      runtime_cuda_visible=$2\n"
        "      if [[ -n $runtime_cuda_visible && ! $runtime_cuda_visible =~ ^([0-9]{1,6}|GPU-[A-Za-z0-9_-]{1,124}|MIG-GPU-[A-Za-z0-9_-]{1,116}/[0-9]+/[0-9]+)$ ]]; then\n"
        "        printf 'CUDA_VISIBLE_DEVICES value is invalid.\\n' >&2\n"
        "        exit 64\n"
        "      fi\n"
        "      if [[ $runtime_cuda_visible =~ ^[0-9]+$ ]] && (( 10#$runtime_cuda_visible > 65535 )); then\n"
        "        printf 'CUDA_VISIBLE_DEVICES value is invalid.\\n' >&2\n"
        "        exit 64\n"
        "      fi\n"
        "      runtime_cuda_visible_set=1\n"
        "      shift 2\n"
        "      ;;\n"
        "    --viewer-user)\n"
        "      (( $# >= 2 )) || { printf 'Viewer SSH username is missing.\\n' >&2; exit 64; }\n"
        "      if (( runtime_viewer_user_set )); then\n"
        "        printf 'elesim-up --viewer-user may be specified only once.\\n' >&2\n"
        "        exit 64\n"
        "      fi\n"
        "      runtime_viewer_user=$2\n"
        "      if [[ ! $runtime_viewer_user =~ ^[A-Za-z_][A-Za-z0-9_.-]{0,31}$ ]]; then\n"
        "        printf 'Invalid Viewer SSH username.\\n' >&2\n"
        "        exit 64\n"
        "      fi\n"
        "      runtime_viewer_user_set=1\n"
        "      shift 2\n"
        "      ;;\n"
        "    *)\n"
        "      compose_args+=(\"$1\")\n"
        "      shift\n"
        "      ;;\n"
        "  esac\n"
        "done\n"
        + (
            f"expected_runtime_uid={shlex.quote(str(runtime_uid))}\n"
            "actual_runtime_uid=\"$(id -u)\"\n"
            "if [[ $actual_runtime_uid != \"$expected_runtime_uid\" ]]; then\n"
            "  printf 'The runtime file for this installation was created with UID %s, but the current UID is %s. Run as the installation owner.\\n' \"$expected_runtime_uid\" \"$actual_runtime_uid\" >&2\n"
            "  exit 77\n"
            "fi\n"
            if runtime_uid is not None
            else ""
        )
        + (
            "if (( runtime_viewer_user_set )); then\n"
            "  viewer_uid=\"$(id -u \"$runtime_viewer_user\" 2>/dev/null || true)\"\n"
            "  if [[ -z $viewer_uid || $viewer_uid != \"$expected_runtime_uid\" ]]; then\n"
            "    printf 'Viewer user %s has a UID different from runtime UID %s. Run Viewer as the installation owner.\\n' \"$runtime_viewer_user\" \"$expected_runtime_uid\" >&2\n"
            "    exit 77\n"
            "  fi\n"
            "fi\n"
            if runtime_uid is not None
            else ""
        )
        + (
            "if (( runtime_cuda_visible_set )); then\n"
            "  printf 'Specific GPU mode owns the Compose device_ids reservation; do not set CUDA_VISIBLE_DEVICES again.\\n' >&2\n"
            "  exit 64\n"
            "fi\n"
            if runtime_gpu_mode == "specific"
            else ""
        )
        + (
            "if (( runtime_cuda_visible_set )) && [[ -n $runtime_cuda_visible ]]; then\n"
            "  printf 'CPU-only installation must not set CUDA_VISIBLE_DEVICES. Configure GPU mode instead.\\n' >&2\n"
            "  exit 64\n"
            "fi\n"
            if runtime_gpu_mode == "cpu"
            else ""
        )
        + "if (( runtime_cuda_visible_set )); then\n"
        "  export CUDA_VISIBLE_DEVICES=$runtime_cuda_visible\n"
        "fi\n"
        "if (( runtime_viewer_user_set )); then\n"
        "  export ELESIM_VIEWER_USER=$runtime_viewer_user\n"
        "else\n"
        "  unset ELESIM_VIEWER_USER\n"
        "fi\n"
        "if (( runtime_viewer_user_set && ! view_requested )); then\n"
        "  printf 'elesim-up --viewer-user requires --view.\\n' >&2\n"
        "  exit 64\n"
        "fi\n"
        "if (( view_requested )); then\n"
        "  export ELESIM_SIM_VIEWER=1\n"
        "else\n"
        "  export ELESIM_SIM_VIEWER=\n"
        "fi\n"
        "if (( no_build_requested )); then\n"
        "  export ELESIM_UP_NO_BUILD=1\n"
        "else\n"
        "  unset ELESIM_UP_NO_BUILD\n"
        "fi\n"
    )
    rendered_roles = " ".join(shlex.quote(str(role)) for role in runtime_roles)
    if not rendered_roles:
        raise ValueError("runtime launcher requires at least one role")
    allowed_role_cases = "|".join(
        shlex.quote(str(role)) for role in runtime_roles
    )
    compose_argument_validation = (
        "runtime_roles=(" + rendered_roles + ")\n"
        + "assigned_roles=$(python3 -c "
        + shlex.quote(
            'import json,sys; s=json.load(open(sys.argv[1], encoding="utf-8")); '
            'r=s.get("assigned_roles"); '
            'r=sys.argv[2:] if r is None else r; '
            'assert isinstance(r,list) and r and all(isinstance(v,str) and v in sys.argv[2:] for v in r) and len(r)==len(set(r)), "invalid assigned_roles"; '
            'print(" ".join(r))'
        )
        + " " + shlex.quote(str(state_path)) + ' "${runtime_roles[@]}") || exit 78\n'
        + 'read -r -a runtime_roles <<< "$assigned_roles"\n'
        "if (( ${#compose_args[@]} == 0 )); then\n"
        "  compose_args=(\"${runtime_roles[@]}\")\n"
        "else\n"
        "  for argument in \"${compose_args[@]}\"; do\n"
        '    if [[ $argument != coturn && " $assigned_roles " != *" $argument "* ]]; then\n'
        "      printf 'Role is not assigned to this host: %s\\n' \"$argument\" >&2; exit 64\n"
        "    fi\n"
        "    case $argument in\n"
        f"      {allowed_role_cases}) ;;\n"
        + (
            "      coturn) ;;\n"
            if has_sim
            else "      coturn) printf 'This installation has no Coturn service.\\n' >&2; exit 64 ;;\n"
        )
        + "      *) printf 'Unsupported elesim-up service argument: %s\\n' \"$argument\" >&2; exit 64 ;;\n"
        "    esac\n"
        "  done\n"
        "fi\n"
        + (
            "if (( view_requested )); then\n"
            "  viewer_sim_selected=0\n"
            "  for argument in \"${compose_args[@]}\"; do\n"
            "    [[ $argument == sim ]] && viewer_sim_selected=1\n"
            "  done\n"
            "  if (( ! viewer_sim_selected )); then\n"
            "    printf 'elesim-up --view requires the Sim service.\\n' >&2\n"
            "    exit 64\n"
            "  fi\n"
            "fi\n"
            if has_sim
            else ""
        )
    )
    viewer_function = (
        _viewer_xhost_function(
            viewer_state,
            xhost_user=viewer_user,
            x11_socket_dir=viewer_x11_socket_dir,
        )
        if (has_sim or "ui" in runtime_roles) and viewer_state is not None
        else ""
    )
    viewer_action = (
        (
            "ui_requested=0\n"
            "for argument in \"${compose_args[@]}\"; do [[ $argument != ui ]] || ui_requested=1; done\n"
            "if (( view_requested || ui_requested )); then\n"
            "  viewer_xhost_enable || exit $?\n"
            "fi\n"
            if viewer_function
            else ""
        )
        + launch_guard
    )
    security_profile = (
        "runtime_security_profile() {\n"
        "  local state_path="
        + shlex.quote(str(state_path))
        + "\n"
        "  if [[ ! -f \"$state_path\" || -L \"$state_path\" ]]; then\n"
        "    printf 'Installation state file is missing or not a regular file: %s\\n' \"$state_path\" >&2\n"
        "    return 78\n"
        "  fi\n"
        "  local profile\n"
        "  if profile=\"$(python3 -c 'import json,sys; "
        "print(json.load(open(sys.argv[1], encoding=\"utf-8\"))"
        ".get(\"dds\", {}).get(\"security_profile\", \"\"))' "
        "\"$state_path\" 2>/dev/null)\"; then\n"
        "    :\n"
        "  else\n"
        "    local status=$?\n"
        "    printf 'Unable to read the DDS security profile from installation state: %s\\n' \"$state_path\" >&2\n"
        "    return \"$status\"\n"
        "  fi\n"
        "  case \"$profile\" in\n"
        "    sros2|trusted-network) printf '%s' \"$profile\" ;;\n"
        "    *) printf 'Unknown DDS security profile: %s\\n' \"$profile\" >&2; return 78 ;;\n"
        "  esac\n"
        "}\n"
        if has_sim
        else ""
    )
    coturn_selection = (
        "  if security_profile=\"$(runtime_security_profile)\"; then\n"
        "    :\n"
        "  else\n"
        "    profile_status=$?\n"
        "    exit \"$profile_status\"\n"
        "  fi\n"
        "  requested_sim=0\n"
        "  requested_coturn=0\n"
        "  for argument in \"${compose_args[@]}\"; do\n"
        "    case $argument in\n"
        "      sim) requested_sim=1 ;;\n"
        "      coturn) requested_coturn=1 ;;\n"
        "    esac\n"
        "  done\n"
        "  if (( requested_coturn && ! requested_sim )); then\n"
        "    printf 'Coturn can only start together with Sim.\\n' >&2\n"
        "    exit 64\n"
        "  fi\n"
        "  if [[ $security_profile == sros2 && requested_sim -eq 1 ]]; then\n"
        "    if (( ! requested_coturn )); then\n"
        "      compose_args+=(coturn)\n"
        "    fi\n"
        "  else\n"
        "    filtered_compose_args=()\n"
        "    for argument in \"${compose_args[@]}\"; do\n"
        "      [[ $argument == coturn ]] && continue\n"
        "      filtered_compose_args+=(\"$argument\")\n"
        "    done\n"
        "    compose_args=(\"${filtered_compose_args[@]}\")\n"
        "    if (( requested_sim )); then\n"
        "      "+command+" stop coturn >/dev/null 2>&1 || true\n"
        "    fi\n"
        "  fi\n"
        if has_sim
        else ""
    )
    rendered_fingerprint_specs = " ".join(
        shlex.quote(f"{image}|{fingerprint}")
        for image, fingerprint in normalized_fingerprints
    )
    docker_fingerprint_format = shlex.quote(
        '{{if .Config.Labels}}{{index .Config.Labels "io.elesim.build_fingerprint"}}{{end}}'
    )
    docker_image_id_format = shlex.quote("{{.Id}}")
    docker_repo_tags_format = shlex.quote("{{range .RepoTags}}{{println .}}{{end}}")
    docker_install_uuid_format = shlex.quote(
        '{{if .Config.Labels}}{{index .Config.Labels "io.elesim.install_uuid"}}{{end}}'
    )
    runtime_image_check = (
        (
            f"runtime_expected_image_fingerprints=({rendered_fingerprint_specs})\n"
            f"runtime_expected_install_uuid={shlex.quote(str(runtime_install_uuid))}\n"
            "  runtime_build_required=0\n"
            "  for runtime_image_spec in \"${runtime_expected_image_fingerprints[@]}\"; do\n"
            "    runtime_image_name=\"${runtime_image_spec%%|*}\"\n"
            "    runtime_expected_fingerprint=\"${runtime_image_spec#*|}\"\n"
            "    runtime_service_name=\"${runtime_image_name#elesim/}\"\n"
            "    runtime_service_name=\"${runtime_service_name%%:*}\"\n"
            "    runtime_service_selected=0\n"
            "    for runtime_argument in \"${compose_args[@]}\"; do\n"
            "      if [[ $runtime_argument == \"$runtime_service_name\" ]]; then\n"
            "        runtime_service_selected=1\n"
            "        break\n"
            "      fi\n"
            "    done\n"
            "    if (( ! runtime_service_selected )); then continue; fi\n"
            f"    runtime_actual_fingerprint=\"$(docker image inspect \"$runtime_image_name\" --format {docker_fingerprint_format} 2>/dev/null || true)\"\n"
            "    if [[ $runtime_actual_fingerprint != \"$runtime_expected_fingerprint\" ]]; then\n"
            "      runtime_build_required=1\n"
            f"      runtime_previous_image_id=\"$(docker image inspect \"$runtime_image_name\" --format {docker_image_id_format} 2>/dev/null || true)\"\n"
            "      if [[ -n $runtime_previous_image_id && $runtime_image_name == *:local ]]; then\n"
            "        runtime_previous_image_specs+=(\"$runtime_image_name|$runtime_previous_image_id\")\n"
            "      fi\n"
            "    fi\n"
            "  done\n"
            "  if (( runtime_build_required )); then\n"
            "    printf '%s\\n' '[elesim-up] Runtime image change detected; building.' >&2\n"
            "  fi\n"
        )
        if normalized_fingerprints
        else "  runtime_build_required=1\n"
    )
    runtime_image_preflight = (
        "runtime_build_required=1\n"
        "runtime_previous_image_specs=()\n"
        "if (( no_build_requested )); then\n"
        "  runtime_build_required=0\n"
        "else\n"
        + runtime_image_check
        + "fi\n"
    )
    runtime_image_cleanup = (
        (
            "if (( compose_status == 0 && runtime_build_required )); then\n"
            "  runtime_cleanup_owned_image() {\n"
            "    local runtime_image_id=\"$1\"\n"
            "    local runtime_image_tags runtime_real_image_tags runtime_image_install_uuid\n"
            "    [[ -n $runtime_image_id ]] || return 0\n"
            f"    runtime_image_tags=\"$(docker image inspect \"$runtime_image_id\" --format {docker_repo_tags_format} 2>/dev/null || true)\"\n"
            "    runtime_real_image_tags=\"${runtime_image_tags//<none>:<none>/}\"\n"
            "    [[ $runtime_real_image_tags =~ [^[:space:]] ]] && return 0\n"
            f"    runtime_image_install_uuid=\"$(docker image inspect \"$runtime_image_id\" --format {docker_install_uuid_format} 2>/dev/null || true)\"\n"
            "    [[ $runtime_image_install_uuid == \"$runtime_expected_install_uuid\" ]] || return 0\n"
            "    if [[ -n \"$(docker ps -aq --filter \"ancestor=$runtime_image_id\" 2>/dev/null || true)\" ]]; then\n"
            "      printf '[elesim-up] Preserving previous image: %s (an existing container still references it)\\n' \"$runtime_image_id\" >&2\n"
            "      return 0\n"
            "    fi\n"
            "    if ! docker image rm \"$runtime_image_id\" >/dev/null; then\n"
            "      printf '[elesim-up] Failed to remove previous image: %s\\n' \"$runtime_image_id\" >&2\n"
            "    fi\n"
            "  }\n"
            "  for runtime_previous_image_spec in \"${runtime_previous_image_specs[@]}\"; do\n"
            "    runtime_previous_image_name=\"${runtime_previous_image_spec%%|*}\"\n"
            "    runtime_previous_image_id=\"${runtime_previous_image_spec#*|}\"\n"
            f"    runtime_new_image_id=\"$(docker image inspect \"$runtime_previous_image_name\" --format {docker_image_id_format} 2>/dev/null || true)\"\n"
            "    if [[ -n $runtime_new_image_id && $runtime_new_image_id != \"$runtime_previous_image_id\" ]]; then\n"
            "      runtime_cleanup_owned_image \"$runtime_previous_image_id\"\n"
            "    fi\n"
            "  done\n"
            "fi\n"
        )
        if normalized_fingerprints and runtime_install_uuid
        else ""
    )
    viewer_preflight = (
        "if (( view_requested )); then\n"
        "  viewer_preflight_status=0\n"
        "  set +e\n"
        "  if (( runtime_build_required == 0 )); then\n"
        "    "
        + command
        + " run --rm -T --no-deps sim --elesim-viewer-preflight\n"
        "  else\n"
        "    "
        + command
        + " run --rm -T --build --no-deps sim --elesim-viewer-preflight\n"
        "  fi\n"
        "  viewer_preflight_status=$?\n"
        "  set -e\n"
        "  if (( viewer_preflight_status != 0 )); then\n"
        "    printf 'Sim Viewer X11/GL preflight failed; the container will not start.\\n' >&2\n"
        "    if (( viewer_xhost_cleanup_on_failure )); then\n"
        "      viewer_xhost_cleanup || viewer_preflight_status=$?\n"
        "    fi\n"
        "    exit \"$viewer_preflight_status\"\n"
        "  fi\n"
        "fi\n"
        if viewer_function
        else ""
    )
    if viewer_function and "ui" in runtime_roles:
        viewer_preflight += (
            "if (( ui_requested )); then\n"
            "  ui_preflight_status=0\n"
            "  ui_build_flags=()\n"
            "  (( ! runtime_build_required )) || ui_build_flags=(--build)\n"
            f"  {command} run --rm -T \"${{ui_build_flags[@]}}\" --no-deps ui --elesim-ui-preflight || ui_preflight_status=$?\n"
            "  if (( ui_preflight_status )); then\n"
            "    if (( viewer_xhost_cleanup_on_failure )); then viewer_xhost_cleanup || ui_preflight_status=$?; fi\n"
            "    exit \"$ui_preflight_status\"\n"
            "  fi\nfi\n"
        )
    viewer_post_cleanup = (
        (
            "if (( compose_status == 0 && ! view_requested && ! ui_requested )); then\n"
            "  headless_sim_selected=0\n"
            "  for argument in \"${compose_args[@]}\"; do\n"
            "    [[ $argument == sim ]] && headless_sim_selected=1\n"
            "  done\n"
            "  if (( headless_sim_selected )); then\n"
            + (
                f"    running_ui=\"$({command} ps --status running -q ui)\"\n"
                "    if [[ -z $running_ui ]]; then viewer_xhost_cleanup || compose_status=$?; fi\n"
                if "ui" in runtime_roles else
                "    viewer_xhost_cleanup || compose_status=$?\n"
            )
            + "    # Only a successfully activated headless Sim supersedes an old\n"
            "    # Viewer.  Partial launches and failed restarts must preserve its\n"
            "    # ACL, as must a running UI on the same display.\n"
            "  fi\n"
            "elif (( compose_status != 0 && (view_requested || ui_requested) )); then\n"
            "  if (( viewer_xhost_cleanup_on_failure )); then\n"
            "    viewer_xhost_cleanup || compose_status=$?\n"
            "  fi\n"
            "fi\n"
            if viewer_function
            else ""
        )
    )
    compose_run = (
        "compose_status=0\n"
        "set +e\n"
        "if (( runtime_build_required == 0 )); then\n"
        "  "
        + command
        + ' up -d --no-build "${compose_args[@]}"\n'
        "else\n"
        "  "
        + command
        + ' up -d --build "${compose_args[@]}"\n'
        "fi\n"
        "compose_status=$?\n"
        "set -e\n"
        + runtime_image_cleanup
        + viewer_post_cleanup
        + "exit \"$compose_status\"\n"
    )
    return (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        + guard
        + security_profile
        + viewer_function
        + view_parse
        + compose_argument_validation
        + viewer_action
        + coturn_selection
        + runtime_image_preflight
        + viewer_preflight
        + compose_run
    )


_RUNTIME_LOG_ROLE_COLORS = {
    "pilot": "\x1b[36m",   # cyan
    "sim": "\x1b[33m",     # yellow
    "ui": "\x1b[32m",      # green
    "robot": "\x1b[35m",   # magenta
    "coturn": "\x1b[34m",  # blue
}
_RUNTIME_LOG_RESET = "\x1b[0m"


def _runtime_log_filter(
    log_aliases: Mapping[str, str] | None,
    *,
    color: bool = False,
) -> str:
    """Replace Compose's leading prefix, optionally coloring live role names."""
    if not log_aliases:
        return ""
    plain_expressions = []
    color_expressions = []
    for name, alias in log_aliases.items():
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", name) or not re.fullmatch(r"[a-zA-Z0-9_-]+", alias):
            raise ValueError("invalid runtime log alias")
        plain_expressions.extend(("-e", shlex.quote(f"s/^{name} *|/{alias} |/")))
        role = alias.rsplit("-", 1)[-1].lower()
        role_color = _RUNTIME_LOG_ROLE_COLORS.get(role)
        colored_alias = (
            f"{role_color}{alias}{_RUNTIME_LOG_RESET}"
            if role_color
        else alias
        )
        color_expressions.extend(
            ("-e", shlex.quote(f"s/^{name} *|/{colored_alias} |/"))
        )
    plain = "sed -u " + " ".join(plain_expressions)
    if not color:
        return " | " + plain
    colored = "sed -u " + " ".join(color_expressions)
    return (
        " | if [[ -t 1 && ${TERM:-} != dumb && -z ${NO_COLOR:-} ]]; then\n"
        f"    {colored}\n"
        "  else\n"
        f"    {plain}\n"
        "  fi"
    )


def _runtime_archive_function(
    *,
    compose: Path,
    logs_root: Path,
    services: tuple[str, ...],
    project: str | None = None,
    log_aliases: Mapping[str, str] | None = None,
) -> str:
    rendered_services = " ".join(shlex.quote(service) for service in services)
    return (
        "archive_path_has_no_symlink_ancestor() {\n"
        "  local target=$1\n"
        "  local probe=$target\n"
        "  local resolved\n"
        "  while [[ ! -e \"$probe\" && ! -L \"$probe\" ]]; do\n"
        "    [[ $probe == / ]] && break\n"
        "    probe=${probe%/*}\n"
        "    [[ -n $probe ]] || probe=/\n"
        "  done\n"
        "  [[ ! -L \"$probe\" ]] || return 1\n"
        "  resolved=\"$(realpath -e -- \"$probe\")\" || return 1\n"
        "  [[ $resolved == \"$probe\" ]]\n"
        "}\n"
        "archive_runtime_logs() {\n"
        f"  local logs_root={shlex.quote(str(logs_root))}\n"
        '  local runs_root="$logs_root/runs"\n'
        '  if ! archive_path_has_no_symlink_ancestor "$logs_root"; then\n'
        "    printf 'Log archive path contains a symlink: %s\\n' "
        '"$logs_root" >&2\n'
        "    return 74\n"
        "  fi\n"
        '  if ! mkdir -p -- "$runs_root"; then\n'
        "    printf 'Unable to create log archive directory: %s\\n' "
        '"$runs_root" >&2\n'
        "    return 74\n"
        "  fi\n"
        '  if ! archive_path_has_no_symlink_ancestor "$logs_root" || '
        '! archive_path_has_no_symlink_ancestor "$runs_root" || '
        '[[ ! -d "$logs_root" || ! -d "$runs_root" ]]; then\n'
        "    printf 'Log archive path is not a safe directory: %s\\n' "
        '"$runs_root" >&2\n'
        "    return 74\n"
        "  fi\n"
        '  if ! chmod 0700 -- "$logs_root" "$runs_root"; then\n'
        "    printf 'Unable to set log archive directory permissions: %s\\n' "
        '"$runs_root" >&2\n'
        "    return 74\n"
        "  fi\n"
        "  local timestamp\n"
        "  if ! timestamp=\"$(date -u +%Y%m%dT%H%M%S.%NZ)\"; then\n"
        "    printf 'Unable to create a UTC log archive timestamp.\\n' >&2\n"
        "    return 74\n"
        "  fi\n"
        '  local run_dir="$runs_root/$timestamp"\n'
        '  if [[ -e "$run_dir" || -L "$run_dir" ]] || '
        '! mkdir -- "$run_dir"; then\n'
        "    printf 'Unable to create unique log archive directory: %s\\n' "
        '"$run_dir" >&2\n'
        "    return 74\n"
        "  fi\n"
        '  if ! chmod 0700 -- "$run_dir"; then\n'
        "    printf 'Unable to set log archive run directory permissions: %s\\n' "
        '"$run_dir" >&2\n'
        "    return 74\n"
        "  fi\n"
        "  local archive_status=0\n"
        "  local service destination\n"
        f"  for service in {rendered_services}; do\n"
        '    destination="$run_dir/$service.log"\n'
        "    if ! docker compose "
        + (("-p " + shlex.quote(project) + " ") if project is not None else "")
        + "-f "
        + shlex.quote(str(compose))
        + ' logs --no-color --timestamps "$service" '
        + ' 2>&1'
        + _runtime_log_filter(log_aliases)
        + '>"$destination"; then\n'
        "      printf 'Failed to save service logs: %s (destination: %s)\\n' "
        '"$service" "$destination" >&2\n'
        "      archive_status=74\n"
        "    fi\n"
        '    if ! chmod 0600 -- "$destination"; then\n'
        "      printf 'Failed to set log file permissions: %s\\n' \"$destination\" >&2\n"
        "      archive_status=74\n"
        "    fi\n"
        "  done\n"
        "  local -a generations=()\n"
        "  local candidate name\n"
        "  shopt -s nullglob\n"
        '  for candidate in "$runs_root"/*; do\n'
        '    [[ -d "$candidate" && ! -L "$candidate" ]] || continue\n'
        '    name="${candidate##*/}"\n'
        "    [[ $name =~ ^[0-9]{8}T[0-9]{6}\\.[0-9]{9}Z$ ]] || continue\n"
        '    generations+=("$candidate")\n'
        "  done\n"
        f"  if (( ${{#generations[@]}} > {RUNTIME_LOG_RETENTION} )); then\n"
        "    mapfile -t generations < <(printf '%s\\n' "
        '"${generations[@]}" | LC_ALL=C sort)\n'
        f"    local remove_count=$((${{#generations[@]}} - {RUNTIME_LOG_RETENTION}))\n"
        "    local index\n"
        "    for ((index = 0; index < remove_count; index++)); do\n"
        '      candidate="${generations[index]}"\n'
        '      if [[ -L "$candidate" || ! -d "$candidate" || '
        '"$candidate" != "$runs_root/"* ]]; then\n'
        "        printf 'Skipping unsafe archive deletion target: %s\\n' "
        '"$candidate" >&2\n'
        "        archive_status=74\n"
        "        continue\n"
        "      fi\n"
        '      if ! rm -rf -- "$candidate"; then\n'
        "        printf 'Old log archive deletion failed: %s\\n' \"$candidate\" >&2\n"
        "        archive_status=74\n"
        "      fi\n"
        "    done\n"
        "  fi\n"
        "  printf 'Log archive: %s\\n' \"$run_dir\"\n"
        '  return "$archive_status"\n'
        "}\n"
    )


def _runtime_presence_function(
    *,
    compose: Path,
    services: tuple[str, ...],
    function_name: str = "runtime_has_role_containers",
    project: str | None = None,
) -> str:
    """Render a bounded role-container presence probe for operator wrappers."""

    command = "docker compose "
    if project is not None:
        command += "-p " + shlex.quote(project) + " "
    command += "-f " + shlex.quote(str(compose))
    rendered_services = " ".join(shlex.quote(service) for service in services)
    return (
        function_name
        + "() {\n"
        "  [[ -n $("
        + command
        + " ps -aq "
        + rendered_services
        + " 2>/dev/null) ]]\n"
        "}\n"
    )


def _runtime_logs_wrapper(
    *,
    compose: Path,
    logs_root: Path,
    services: tuple[str, ...],
    archive_enabled: bool,
    guard: str,
    project: str | None = None,
    log_aliases: Mapping[str, str] | None = None,
) -> str:
    command = "docker compose "
    if project is not None:
        command += "-p " + shlex.quote(project) + " "
    command += "-f " + shlex.quote(str(compose))
    rendered_services = " ".join(shlex.quote(service) for service in services)
    archive = (
        _runtime_archive_function(
            compose=compose,
            logs_root=logs_root,
            log_aliases=log_aliases,
            services=services,
            project=project,
        )
        if archive_enabled
        else ""
    )
    save_action = (
        "  archive_runtime_logs\n"
        if archive_enabled
        else (
            "  printf 'Runtime text log archiving is disabled for this installation.\\n' >&2\n"
            "  exit 64\n"
        )
    )
    return (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "umask 077\n"
        + guard
        + archive
        + _runtime_presence_function(compose=compose, services=services, project=project)
        + "if (( $# == 0 )); then\n"
        + "  if ! runtime_has_role_containers; then\n"
        + "    printf 'No running EleSim role container was found. Run elesim-up first.\\n' >&2\n"
        + "    exit 3\n"
        + "  fi\n"
        + ("  " if log_aliases else "  exec ")
        + command
        + " logs -f " + rendered_services
        + _runtime_log_filter(log_aliases, color=True) + "\n"
        + "  exit $?\n"
        + "fi\n"
        + "if (( $# == 1 )) && [[ $1 == --save ]]; then\n"
        + "  if ! runtime_has_role_containers; then\n"
        + "    printf 'No EleSim role container is available for log saving. Run elesim-up first.\\n' >&2\n"
        + "    exit 3\n"
        + "  fi\n"
        + save_action
        + "  exit $?\n"
        + "fi\n"
        + "printf 'Usage: elesim-logs [--save]\\n' >&2\n"
        + "exit 64\n"
    )


def _runtime_down_wrapper(
    *,
    compose: Path,
    logs_root: Path,
    services: tuple[str, ...],
    archive_enabled: bool,
    guard: str,
    viewer_state: Path | None = None,
    viewer_user: str = "root",
    infrastructure_services: tuple[str, ...] = (),
    project: str | None = None,
    instance_scoped: bool = False,
    manager_container: str = "elesim-manager",
    log_aliases: Mapping[str, str] | None = None,
) -> str:
    if instance_scoped and not services:
        raise ValueError("instance-scoped runtime down requires services")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", manager_container):
        raise ValueError(f"invalid manager container name: {manager_container!r}")
    command = "docker compose "
    if project is not None:
        command += "-p " + shlex.quote(project) + " "
    command += "-f " + shlex.quote(str(compose))
    shutdown_command = command + " --progress quiet"
    rendered_services = " ".join(shlex.quote(service) for service in services)
    manager_purge = (
        (
            "purge_requested=0\n"
            "if (( $# > 0 )) && [[ $1 == --purge ]]; then\n"
            "  purge_requested=1\n"
            "  shift\n"
            "fi\n"
        )
        if instance_scoped
        else (
        "purge_requested=0\n"
        "if (( $# > 0 )) && [[ $1 == --purge ]]; then\n"
        "  purge_requested=1\n"
        "  shift\n"
        "fi\n"
        "purge_manager() {\n"
        "  (( purge_requested )) || return 0\n"
        f"  if ! docker container inspect {shlex.quote(manager_container)} >/dev/null 2>&1; then\n"
        "    return 0\n"
        "  fi\n"
        f"  docker rm -f {shlex.quote(manager_container)} >/dev/null\n"
        "}\n"
        )
    )
    manager_purge_action = (
        "manager_purge_status=0\n"
        if instance_scoped
        else (
        "manager_purge_status=0\n"
        "purge_manager || manager_purge_status=$?\n"
        )
    )
    shutdown_function = (
        (
            "shutdown_runtime() {\n"
            "  if runtime_has_role_containers; then\n"
            f"    {shutdown_command} stop {rendered_services}\n"
            "  else\n"
            "    printf 'EleSim role container is not running.\\n' >&2\n"
            "  fi\n"
            "  if (( purge_requested )); then\n"
            f"    {command} rm -f -s {rendered_services}\n"
            "  fi\n"
            "}\n"
        )
        if instance_scoped
        else (
        "shutdown_runtime() {\n"
        "  if (( purge_requested )); then\n"
        f"    {shutdown_command} down --remove-orphans\n"
        "  elif runtime_has_role_containers; then\n"
        f"    {command} rm -f -s {rendered_services}\n"
        "  else\n"
        "    printf 'EleSim role container is not running; the Tailscale sidecar is retained.\\n' >&2\n"
        "  fi\n"
        "}\n"
        if infrastructure_services
        else (
            "shutdown_runtime() {\n"
            f"  {shutdown_command} down --remove-orphans\n"
            "}\n"
        )
        )
    )
    presence = _runtime_presence_function(
        compose=compose, services=services, project=project
    )
    project_presence = _runtime_presence_function(
        compose=compose,
        services=(*services, *infrastructure_services),
        function_name="runtime_has_project_containers",
        project=project,
    )
    viewer_function = (
        _viewer_xhost_function(viewer_state, xhost_user=viewer_user)
        if viewer_state is not None
        else ""
    )
    if not archive_enabled:
        if viewer_function:
            return (
                "#!/usr/bin/env bash\n"
                "set -euo pipefail\n"
                + guard
                + viewer_function
                + manager_purge
                + presence
                + project_presence
                + shutdown_function
                + "if (( $# != 0 )); then\n"
                + "  printf 'Usage: elesim-down [--purge]\n' >&2\n"
                + "  exit 64\n"
                + "fi\n"
                + "down_status=0\n"
                + "if runtime_has_project_containers; then\n"
                + "  set +e\n"
                + "shutdown_runtime\n"
                + "  down_status=$?\n"
                + "  set -e\n"
                + "else\n"
                + "  printf 'EleSim role container is not running.\\n' >&2\n"
                + "fi\n"
                + manager_purge_action
                + "if (( manager_purge_status != 0 )); then\n"
                + "  exit \"$manager_purge_status\"\n"
                + "fi\n"
                + "viewer_status=0\n"
                + "viewer_xhost_cleanup || viewer_status=$?\n"
                + "if (( down_status != 0 )); then\n"
                + "  exit \"$down_status\"\n"
                + "fi\n"
                + "exit \"$viewer_status\"\n"
            )
        return (
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            + guard
            + manager_purge
            + presence
            + project_presence
            + shutdown_function
            + "if (( $# != 0 )); then\n"
            + "  printf 'Usage: elesim-down [--purge]\\n' >&2\n"
            + "  exit 64\n"
            + "fi\n"
            + "if runtime_has_project_containers; then\n"
            + "  set +e\n"
            + "shutdown_runtime\n"
            + "  down_status=$?\n"
            + "  set -e\n"
            + "else\n"
            + "  printf 'EleSim role container is not running.\\n' >&2\n"
            + "  down_status=0\n"
            + "fi\n"
            + manager_purge_action
            + "if (( down_status != 0 )); then\n"
            + "  exit \"$down_status\"\n"
            + "fi\n"
            + "if (( manager_purge_status != 0 )); then\n"
            + "  exit \"$manager_purge_status\"\n"
            + "fi\n"
        )
    return (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "umask 077\n"
        + guard
        + viewer_function
        + manager_purge
        + presence
        + project_presence
        + shutdown_function
        + "if (( $# != 0 )); then\n"
        + "  printf 'Usage: elesim-down [--purge]\\n' >&2\n"
        + "  exit 64\n"
        + "fi\n"
        + _runtime_archive_function(
            compose=compose,
            logs_root=logs_root,
            log_aliases=log_aliases,
            services=services,
            project=project,
        )
        + "archive_status=0\n"
        + "runtime_present=0\n"
        + "project_present=0\n"
        + "if runtime_has_role_containers; then\n"
        + "  runtime_present=1\n"
        + "  archive_runtime_logs || archive_status=$?\n"
        + "else\n"
        + "  printf 'EleSim role container is not running; skipping log archive.\\n' >&2\n"
        + "fi\n"
        + "if runtime_has_project_containers; then\n"
        + "  project_present=1\n"
        + "fi\n"
        + "down_status=0\n"
        + "if (( project_present )); then\n"
        + "  shutdown_runtime || down_status=$?\n"
        + "else\n"
        + "  printf 'EleSim role container is not running.\\n' >&2\n"
        + "fi\n"
        + manager_purge_action
        + "viewer_status=0\n"
        + (
            "viewer_xhost_cleanup || viewer_status=$?\n"
            if viewer_function
            else ""
        )
        + "if (( down_status != 0 )); then\n"
        + "  exit \"$down_status\"\n"
        + "fi\n"
        + "if (( manager_purge_status != 0 )); then\n"
        + "  exit \"$manager_purge_status\"\n"
        + "fi\n"
        + "if (( archive_status != 0 )); then\n"
        + "  exit \"$archive_status\"\n"
        + "fi\n"
        + "exit \"$viewer_status\"\n"
    )


def _is_within(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


__all__ = ["ContainerAction", "ContainerInstaller", "build_container_plan"]
