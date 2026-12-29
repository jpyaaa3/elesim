from __future__ import annotations

import concurrent.futures
import ast
import hashlib
import http.client
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import threading
import urllib.error
import urllib.request
from pathlib import Path, PurePosixPath

import pytest

from installer import bootstrap as bootstrap_module
from installer.bootstrap import (
    BootstrapError,
    _atomic_write_json,
    _ensure_bootstrap_pip,
    _snapshot_root,
    archive_url,
    download_source,
    needs_controlling_terminal,
    safe_extract_archive,
    setup_arguments,
    validate_bootstrap_contract,
    validate_bootstrap_generation,
    _write_source_revision_handoff,
)


def _archive(
    path: Path,
    members: dict[str, bytes],
    *,
    commit: str | None = None,
) -> None:
    options: dict[str, object] = {}
    if commit is not None:
        options = {
            "format": tarfile.PAX_FORMAT,
            "pax_headers": {"comment": commit},
        }
    with tarfile.open(path, "w:gz", **options) as bundle:
        for name, payload in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            info.mode = 0o644
            bundle.addfile(info, io.BytesIO(payload))


def _archive_payload(
    tmp_path: Path,
    *,
    root: str = "elesim-main",
    project: bytes = b'[project]\nversion = "0.2.1"\n',
    commit: str | None = None,
    extra_members: dict[str, bytes] | None = None,
) -> bytes:
    archive = tmp_path / f"{root}.tgz"
    members = {
        f"{root}/{relative}": payload
        for relative, payload in _minimal_snapshot_members(project=project).items()
    }
    members.update(
        {f"{root}/{name}": payload for name, payload in (extra_members or {}).items()}
    )
    _archive(
        archive,
        members,
        commit=commit,
    )
    return archive.read_bytes()


def _minimal_snapshot_members(*, project: bytes = b"[project]\n") -> dict[str, bytes]:
    members: dict[str, bytes] = {
        "payload/runtime/docker/setup/app/pyproject.toml": project,
        "payload/runtime/docker/setup/app/requirements.lock": b"",
        "payload/runtime/docker/setup/app/elesim_setup/__init__.py": b"",
        "payload/runtime/docker/setup/app/elesim_setup/cli.py": b"",
        "payload/runtime/docker/setup/app/elesim_setup/native_index.json": b"{}",
        "payload/runtime/docker/setup/app/elesim_setup/network.py": b"",
        "payload/runtime/docker/setup/app/elesim_connections/connections.py": b"",
        "payload/runtime/docker/setup/app/elesim_setup/uninstall.py": b"",
        "payload/runtime/docker/setup/app/elesim_setup/host_proxy.py": b"",
        "payload/runtime/common/protocol/pyproject.toml": b"[project]\n",
        "payload/runtime/common/protocol/elesim_protocol/__init__.py": b"",
        "payload/runtime/common/elesim_interfaces/CMakeLists.txt": (
            b"rosidl_generate_interfaces(${PROJECT_NAME}\n"
            b'  "msg/RgbdFrame.msg"\n'
            b'  "srv/OpenSimulationSession.srv"\n'
            b'  "action/RunOperatorWorkflow.action"\n'
            b")\n"
        ),
        "payload/runtime/common/elesim_interfaces/package.xml": b"",
        "payload/runtime/common/elesim_interfaces/msg/RgbdFrame.msg": b"",
        "payload/runtime/common/elesim_interfaces/srv/OpenSimulationSession.srv": b"",
        "payload/runtime/common/elesim_interfaces/action/RunOperatorWorkflow.action": b"",
        "installer/bootstrap.py": b"# bootstrap\n",
        "installer/install.sh": b"#!/bin/sh\n",
        "installer/bootstrap-contract.json": json.dumps(
            {
                "schema_version": 1,
                "bootstrap_api": 1,
                "required_commands": ["wizard", "gui", "install", "update", "status"],
            }
        ).encode("utf-8"),
        "payload/runtime/docker/shared/Dockerfile.app": b"FROM scratch\n",
        "payload/runtime/docker/sim/Dockerfile.final": b"fixture\n",
        "payload/runtime/docker/sim/quadrants/Dockerfile.stage": b"fixture\n",
        "payload/runtime/docker/sim/quadrants/build.sh": b"fixture\n",
        "payload/runtime/docker/sim/quadrants/newton-args.patch": b"fixture\n",
        "payload/runtime/docker/sim/quadrants/whole-kernel-cse.patch": b"fixture\n",
        "payload/runtime/docker/sim/quadrants/scene-compile.patch": b"fixture\n",
        "payload/runtime/docker/sim/app/elesim_sim/simulation/genesis/stationary_joints.patch": b"fixture\n",
        "payload/runtime/docker/sim/app/elesim_sim/simulation/genesis/rigid_substeps.patch": b"fixture\n",
        "payload/runtime/docker/sim/app/elesim_sim/simulation/genesis/frozen_import.patch": b"fixture\n",
        "payload/runtime/docker/sim/app/elesim_sim/simulation/genesis/Dockerfile.import": b"fixture\n",
        "payload/runtime/docker/sim/app/elesim_sim/simulation/genesis/verify_engine.py": b"fixture\n",
        "payload/runtime/docker/shared/install_go2_pympc.sh": b"#!/bin/sh\n",
        "payload/runtime/docker/shared/generate_go2_pympc.py": b"#!/usr/bin/env python3\n",
        "payload/runtime/docker/shared/install_jetson_cuda.sh": b"#!/bin/sh\n",
        "payload/runtime/docker/shared/install_curobo.sh": b"#!/bin/sh\n",
        "payload/runtime/docker/shared/patch_curobo.py": b"# patch\n",
        "payload/runtime/docker/pilot/requirements.jetson.lock": b"",
        "payload/runtime/docker/setup/Dockerfile": b"FROM scratch\n",
        "payload/runtime/docker/setup/tools-entrypoint": b"#!/bin/sh\n",
        "payload/runtime/docker/shared/robotpkg.asc": b"public key\n",
        "payload/runtime/docker/dev/Dockerfile": b"FROM scratch\n",
        "payload/runtime/docker/dev/requirements.lock": b"",
        "payload/runtime/docker/dev/entrypoint.sh": b"#!/bin/sh\n",
        "payload/runtime/docker/dev/dev-env.sh": b"#!/bin/sh\n",
        "payload/data/models/assemblies/zed-mini/bundle.json": b"{}\n",
        "payload/data/models/assemblies/d435/bundle.json": b"{}\n",
        "payload/data/models/perception/yolov8n-seg.pt": b"weights\n",
        "payload/data/models/arm/default.json": b"{}\n",
        "payload/data/models/planning/zed-mini/arm.urdf": b"<robot/>\n",
        "payload/data/models/planning/zed-mini/robot.yml": b"{}\n",
        "payload/data/models/planning/zed-mini/metadata.json": b"{}\n",
        "payload/data/policies/wrap-grasp/interface.json": b"{}\n",
        "payload/data/policies/wrap-grasp/policy.pt": b"policy\n",
        "payload/data/models/objects/demo_box.obj": b"o box\n",
        "payload/data/calibration/cameras/zed_mini.hand_eye.json": b"{}\n",
        "payload/data/calibration/cameras/d435.hand_eye.json": b"{}\n",
        "payload/config/pilot/imu_models/identity.json": b"{}\n",
        "payload/config/pilot/imu_models/README.md": b"Identity model.\n",
        "payload/runtime/native/robot/firmware/README.md": b"Teensy firmware.\n",
        "payload/runtime/native/robot/firmware/teensy_dual_bno080/teensy_dual_bno080.ino": b"void setup() {}\nvoid loop() {}\n",
    }
    for role in ("pilot", "sim", "ui", "robot"):
        runtime = bootstrap_module._BOOTSTRAP_ROLE_RUNTIMES[role]
        application = bootstrap_module._BOOTSTRAP_ROLE_APPLICATIONS[role]
        members[(application / "pyproject.toml").as_posix()] = b"[project]\n"
        members[(runtime / "requirements.lock").as_posix()] = b""
        members[(application / f"elesim_{role}/__init__.py").as_posix()] = b""
    for role in ("pilot", "sim", "ui"):
        members[f"payload/runtime/docker/{role}/entrypoint"] = b"#!/bin/sh\n"
    for relative in bootstrap_module._BOOTSTRAP_SETUP_PYTHON_FILES:
        members.setdefault(relative.as_posix(), b"")
    for relative in bootstrap_module._BOOTSTRAP_CONNECTION_PYTHON_FILES:
        members.setdefault(relative.as_posix(), b"")
    for relative in bootstrap_module._BOOTSTRAP_PROTOCOL_PYTHON_FILES:
        members.setdefault(relative.as_posix(), b"")
    for relative in bootstrap_module._BOOTSTRAP_ROLE_ENTRYPOINT_FILES:
        members.setdefault(relative.as_posix(), b"")
    for relative in bootstrap_module._BOOTSTRAP_ROLE_CONFIG_FILES:
        members.setdefault(relative.as_posix(), b"{}\n")
    for relative in bootstrap_module._BOOTSTRAP_ROBOT_NATIVE_FILES:
        members.setdefault(relative.as_posix(), b"")
    return members


class _Response(io.BytesIO):
    def __init__(
        self,
        payload: bytes = b"",
        *,
        status: int = 200,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(payload)
        self.status = status
        self.headers = headers or {}

    def getcode(self) -> int:
        return self.status


class _BrokenResponse(_Response):
    def read(self, size: int = -1) -> bytes:
        raise http.client.IncompleteRead(b"partial", 1024)


class _URLSequence:
    def __init__(self, *responses: _Response | BaseException) -> None:
        self.responses = list(responses)
        self.requests: list[urllib.request.Request] = []

    def __call__(
        self,
        request: urllib.request.Request,
        *,
        timeout: int,
    ) -> _Response:
        assert timeout == 60
        self.requests.append(request)
        if not self.responses:
            raise AssertionError("unexpected URL request")
        response = self.responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        return response


def _headers(request: urllib.request.Request) -> dict[str, str]:
    return {key.lower(): value for key, value in request.header_items()}


def _write_valid_snapshot(snapshot: Path, root_name: str = "elesim-main") -> None:
    root = snapshot / root_name
    for relative, payload in _minimal_snapshot_members().items():
        destination = root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(payload)
    (snapshot / ".elesim-source-complete").write_text(root_name + "\n")


def test_source_snapshot_allows_explicitly_excluded_public_examples(
    tmp_path: Path,
) -> None:
    snapshot = tmp_path / "snapshot"
    _write_valid_snapshot(snapshot)
    root = snapshot / "elesim-main"
    for relative in bootstrap_module._BOOTSTRAP_EXCLUDED_CONFIG_FILES:
        destination = root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text("public: true\n", encoding="utf-8")

    bootstrap_module._validate_source_snapshot(root)


@pytest.mark.parametrize(
    "relative",
    [
        "payload/runtime/docker/sim/Dockerfile.final",
        "payload/runtime/docker/sim/quadrants/Dockerfile.stage",
        "payload/runtime/docker/sim/quadrants/build.sh",
        "payload/runtime/docker/sim/quadrants/newton-args.patch",
        "payload/runtime/docker/sim/quadrants/whole-kernel-cse.patch",
        "payload/runtime/docker/sim/quadrants/scene-compile.patch",
        "payload/runtime/docker/sim/app/elesim_sim/simulation/genesis/verify_engine.py",
        "payload/runtime/native/robot/native_arm/build.py",
        "payload/runtime/native/robot/native_arm/control.cpp",
        "payload/runtime/native/robot/native_arm/control.h",
        "payload/runtime/native/robot/native_arm/current_trace.h",
        "payload/runtime/native/robot/native_arm/motion_limits.h",
        "payload/runtime/native/robot/native_arm/correction_model.cpp",
        "payload/runtime/native/robot/native_arm/correction_model.h",
        "payload/runtime/native/robot/native_arm/vendor/LICENSE",
        "payload/runtime/native/robot/native_arm/vendor/dynamixel_sdk/dynamixel_sdk.h",
        "payload/runtime/native/robot/native_arm/vendor/dynamixel_sdk/port_handler_linux.cpp",
        "payload/runtime/native/robot/native_arm/vendor/dynamixel_sdk/group_handler.h",
        "payload/runtime/docker/setup/app/elesim_setup/cli.py",
        "payload/runtime/docker/setup/app/elesim_setup/network.py",
        "payload/runtime/docker/setup/app/elesim_connections/connections.py",
        "payload/runtime/docker/setup/app/elesim_setup/uninstall.py",
        "payload/runtime/docker/setup/app/elesim_setup/host_proxy.py",
        "payload/runtime/docker/setup/app/elesim_setup/ownership.py",
        "payload/runtime/docker/setup/app/elesim_setup/runtime_status.py",
        "payload/runtime/docker/setup/app/elesim_setup/shell.py",
        "payload/runtime/docker/shared/install_go2_pympc.sh",
        "payload/runtime/docker/shared/generate_go2_pympc.py",
        "payload/runtime/docker/setup/app/elesim_setup/instance_runtime.py",
        "payload/runtime/docker/setup/app/elesim_setup/instance_listing.py",
        "payload/runtime/docker/pilot/app/elesim_pilot/main.py",
        "payload/runtime/native/robot/app/elesim_robot/go2/unitree_bridge_daemon.py",
        "payload/config/pilot/runtime.yaml",
        "payload/config/sim/runtime.yaml",
    ],
)
def test_source_snapshot_requires_install_input(tmp_path: Path, relative: str) -> None:
    snapshot = tmp_path / "snapshot"
    _write_valid_snapshot(snapshot)
    root = snapshot / "elesim-main"
    (root / relative).unlink()

    with pytest.raises(BootstrapError, match="missing required setup files") as error:
        bootstrap_module._validate_source_snapshot(root)
    assert str(error.value).endswith(f": {relative}"), (
        f"Expected only the removed input {relative} to be reported, got {error.value}"
    )


def test_source_snapshot_rejects_unowned_setup_python_module(
    tmp_path: Path,
) -> None:
    snapshot = tmp_path / "snapshot"
    _write_valid_snapshot(snapshot)
    root = snapshot / "elesim-main"
    (root / "payload/runtime/docker/setup/app/elesim_setup/dummy.py").write_text(
        "", encoding="utf-8"
    )

    with pytest.raises(BootstrapError, match="unexpected setup Python"):
        bootstrap_module._validate_source_snapshot(root)


def test_bootstrap_manifest_covers_actual_shipped_role_configs() -> None:
    root = Path(__file__).resolve().parents[3]
    actual = {
        PurePosixPath(p.relative_to(root).as_posix())
        for role in ("pilot", "sim", "ui", "robot")
        for p in (root / "payload/config" / role).rglob("*")
        if p.is_file()
    } - bootstrap_module._BOOTSTRAP_EXCLUDED_CONFIG_FILES
    assert actual == bootstrap_module._BOOTSTRAP_ROLE_CONFIG_FILES


def test_bootstrap_manifest_covers_actual_protocol_python_modules() -> None:
    """New wire helpers must be owned before an update can load the snapshot."""
    root = Path(__file__).resolve().parents[3]
    actual = {
        PurePosixPath(p.relative_to(root).as_posix())
        for p in (root / 'payload/runtime/common/protocol/elesim_protocol').rglob('*.py')
    }
    assert actual == bootstrap_module._BOOTSTRAP_PROTOCOL_PYTHON_FILES


def test_bootstrap_manifest_covers_all_setup_relative_imports() -> None:
    """The curl snapshot must include every setup module's local imports."""
    repository_root = Path(__file__).resolve().parents[3]
    setup_root = repository_root / "payload/runtime/docker/setup/app/elesim_setup"
    manifest = bootstrap_module._BOOTSTRAP_SETUP_PYTHON_FILES
    sources = sorted(setup_root.glob("*.py"))
    assert {"cli.py", "instance_runtime.py", "instance_security.py"} <= {p.name for p in sources}

    assert {
        PurePosixPath(
            "payload/runtime/docker/setup/app/elesim_setup"
        ) / f"{source.stem}.py"
        for source in sources
    } == manifest

    for source in sources:
        tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom) or node.level != 1:
                continue
            assert node.module is not None
            imported = node.module.split(".", 1)[0]
            expected = PurePosixPath(
                "payload/runtime/docker/setup/app/elesim_setup"
            ) / f"{imported}.py"
            assert expected in manifest, f"{source.name} imports unowned {imported}.py"
            assert (repository_root / expected).is_file()


def test_source_snapshot_rejects_nested_setup_python_package(
    tmp_path: Path,
) -> None:
    snapshot = tmp_path / "snapshot"
    _write_valid_snapshot(snapshot)
    root = snapshot / "elesim-main"
    rogue = root / "payload/runtime/docker/setup/app/elesim_setup/rogue"
    rogue.mkdir()
    (rogue / "__init__.py").write_text("", encoding="utf-8")
    (rogue / "payload.py").write_text("", encoding="utf-8")

    with pytest.raises(BootstrapError, match="unexpected setup Python"):
        bootstrap_module._validate_source_snapshot(root)


def test_source_snapshot_rejects_unowned_protocol_python_module(
    tmp_path: Path,
) -> None:
    snapshot = tmp_path / "snapshot"
    _write_valid_snapshot(snapshot)
    root = snapshot / "elesim-main"
    (root / "payload/runtime/common/protocol/elesim_protocol/dummy.py").write_text(
        "", encoding="utf-8"
    )

    with pytest.raises(BootstrapError, match="unexpected protocol Python"):
        bootstrap_module._validate_source_snapshot(root)


def test_protocol_tracing_module_is_owned_by_bootstrap_manifest() -> None:
    assert (
        PurePosixPath("payload/runtime/common/protocol/elesim_protocol/tracing.py")
        in bootstrap_module._BOOTSTRAP_PROTOCOL_PYTHON_FILES
    )


def test_protocol_encoded_rgbd_module_is_owned_by_bootstrap_manifest() -> None:
    assert (
        PurePosixPath("payload/runtime/common/protocol/elesim_protocol/encoded_rgbd.py")
        in bootstrap_module._BOOTSTRAP_PROTOCOL_PYTHON_FILES
    )


def test_sim_mock_object_is_owned_by_bootstrap_manifest() -> None:
    assert (
        PurePosixPath("payload/data/models/objects/demo_box.obj")
        in bootstrap_module._BOOTSTRAP_REQUIRED_TREE_FILES
    )


@pytest.mark.parametrize(
    "relative",
    (
        "msg/Extra.msg",
        "srv/Extra.srv",
        "action/Extra.action",
    ),
)
def test_source_snapshot_requires_every_cmake_declared_rosidl_source(
    tmp_path: Path,
    relative: str,
) -> None:
    snapshot = tmp_path / "snapshot"
    _write_valid_snapshot(snapshot)
    root = snapshot / "elesim-main"
    interfaces = root / "payload/runtime/common/elesim_interfaces"
    (interfaces / "CMakeLists.txt").write_text(
        "rosidl_generate_interfaces(${PROJECT_NAME}\n"
        '  "msg/RgbdFrame.msg"\n'
        '  "srv/OpenSimulationSession.srv"\n'
        '  "action/RunOperatorWorkflow.action"\n'
        '  "msg/Extra.msg"\n'
        '  "srv/Extra.srv"\n'
        '  "action/Extra.action"\n'
        ")\n",
        encoding="utf-8",
    )
    for extra in ("msg/Extra.msg", "srv/Extra.srv", "action/Extra.action"):
        source = interfaces / extra
        source.parent.mkdir(exist_ok=True)
        source.write_text("", encoding="utf-8")
    (interfaces / relative).unlink()

    with pytest.raises(BootstrapError, match="ROSIDL source manifest mismatch") as error:
        bootstrap_module._validate_source_snapshot(root)
    assert f"missing={[relative]!r}" in str(error.value)


def test_archive_url_uses_configurable_repository_and_ref() -> None:
    assert archive_url("owner/project", "release/v1") == (
        "https://codeload.github.com/owner/project/tar.gz/release%2Fv1"
    )


def test_safe_extract_returns_valid_source_root(tmp_path: Path) -> None:
    archive = tmp_path / "source.tgz"
    _archive(
        archive,
        {
            "elesim-main/payload/runtime/docker/setup/app/pyproject.toml": b"[project]\n",
            "elesim-main/payload/runtime/common/protocol/pyproject.toml": b"[project]\n",
            "elesim-main/payload/runtime/docker/shared/install_go2_pympc.sh": b"#!/bin/sh\n",
            "elesim-main/payload/runtime/docker/shared/generate_go2_pympc.py": b"#!/usr/bin/env python3\n",
        },
    )
    root = safe_extract_archive(archive, tmp_path / "out")
    assert root.name == "elesim-main"
    assert (root / "payload/runtime/docker/setup/app/pyproject.toml").is_file()
    assert (root / "payload/runtime/docker/shared/install_go2_pympc.sh").is_file()
    assert (root / "payload/runtime/docker/shared/generate_go2_pympc.py").is_file()


def test_downloaded_robot_native_sources_build_without_checkout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    native = PurePosixPath("payload/runtime/native/robot/native_arm")
    source = Path(__file__).resolve().parents[3] / native
    native_members = {
        (native / path.relative_to(source).as_posix()).as_posix(): path.read_bytes()
        for path in source.rglob("*")
        if path.is_file()
        and (path.suffix in {".py", ".cpp", ".h"} or path.name in {"LICENSE", "README.md"})
    }
    opener = _URLSequence(
        _Response(_archive_payload(tmp_path, extra_members=native_members))
    )
    monkeypatch.setattr(urllib.request, "urlopen", opener)

    root = download_source("https://archives.example/robot.tar.gz", tmp_path)

    for relative, expected in native_members.items():
        assert (root / relative).is_file(), relative
        assert (root / relative).read_bytes() == expected
    bootstrap_module._validate_source_snapshot(root)
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("native arm compilation needs g++")
    monkeypatch.setenv("CXX", compiler)
    library = tmp_path / "installed/native/libelesim_arm.so"
    subprocess.run(
        [sys.executable, str(root / native / "build.py"), str(library)],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    assert library.is_file() and library.stat().st_size > 0


def test_curl_snapshot_excludes_build_test_doubles(tmp_path: Path) -> None:
    archive = tmp_path / "source.tgz"
    excluded = (
        "workbench/tests/setup/test_docker_cache_layout.py",
        "payload/runtime/docker/setup/app/tests/fake_docker.py",
        "payload/runtime/docker/setup/app/fixtures/fake_output.json",
    )
    _archive(archive, {
        "elesim-main/payload/runtime/docker/setup/app/pyproject.toml": b"[project]\n",
        "elesim-main/payload/runtime/common/protocol/pyproject.toml": b"[project]\n",
        **{f"elesim-main/{path}": b"test-only\n" for path in excluded},
    })
    root = safe_extract_archive(archive, tmp_path / "out")
    assert all(not (root / path).exists() for path in excluded)


def test_safe_extract_ignores_links_outside_install_source_boundary(
    tmp_path: Path,
) -> None:
    archive = tmp_path / "source-with-log-link.tgz"
    with tarfile.open(archive, "w:gz") as bundle:
        root = "elesim-main"
        for name, payload in {
            f"{root}/payload/runtime/docker/setup/app/pyproject.toml": b"[project]\n",
            f"{root}/payload/runtime/common/protocol/pyproject.toml": b"[project]\n",
        }.items():
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            info.mode = 0o644
            bundle.addfile(info, io.BytesIO(payload))
        link = tarfile.TarInfo(f"{root}/log/latest")
        link.type = tarfile.SYMTYPE
        link.linkname = "latest_version-check"
        bundle.addfile(link)

    extracted = safe_extract_archive(archive, tmp_path / "out")

    assert extracted.name == "elesim-main"
    assert not (extracted / "log").exists()


@pytest.mark.parametrize(
    "relative",
    (
        "payload/runtime/docker/setup/app/elesim_connections/connections.py",
        "payload/runtime/native/robot/native_arm/control.cpp",
        "payload/runtime/native/robot/native_arm/vendor/dynamixel_sdk/port_handler_linux.cpp",
    ),
)
def test_safe_extract_rejects_links_inside_install_source_boundary(
    tmp_path: Path,
    relative: str,
) -> None:
    archive = tmp_path / "source-with-source-link.tgz"
    with tarfile.open(archive, "w:gz") as bundle:
        link = tarfile.TarInfo(f"elesim-main/{relative}")
        link.type = tarfile.SYMTYPE
        link.linkname = "other.py"
        bundle.addfile(link)

    with pytest.raises(BootstrapError, match="Unsupported archive link/device"):
        safe_extract_archive(archive, tmp_path / "out")


def test_safe_extract_rejects_path_traversal(tmp_path: Path) -> None:
    archive = tmp_path / "bad.tgz"
    _archive(archive, {"../escape": b"bad"})
    with pytest.raises(BootstrapError, match="unsafe"):
        safe_extract_archive(archive, tmp_path / "out")
    assert not (tmp_path / "escape").exists()


def test_download_source_uses_full_url_hash_and_ignores_legacy_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    url = "https://archives.example/elesim.tar.gz?signature=secret"
    legacy = tmp_path / "sources" / hashlib.sha256(url.encode()).hexdigest()[:16]
    legacy_root = legacy / "elesim-old"
    (legacy_root / "payload/runtime/docker/setup/app").mkdir(parents=True)
    (legacy_root / "payload/runtime/docker/setup/app/pyproject.toml").write_text("[project]\n")
    (legacy / ".elesim-source-complete").write_text("elesim-old\n")
    opener = _URLSequence(_Response(_archive_payload(tmp_path)))
    monkeypatch.setattr(urllib.request, "urlopen", opener)

    root = download_source(url, tmp_path)

    assert len(opener.requests) == 1
    assert root != legacy_root
    assert root.is_relative_to(
        tmp_path / "sources-v2" / hashlib.sha256(url.encode()).hexdigest()
    )
    assert legacy_root.is_dir()
    assert url not in capsys.readouterr().out
    assert "signature=secret" not in root.parents[2].joinpath("current.json").read_text()


def test_download_source_caches_only_install_source_boundary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = _archive_payload(
        tmp_path,
        extra_members={
            "payload/runtime/docker/dev/Dockerfile": b"FROM ubuntu:22.04\n",
            "payload/runtime/docker/dev/requirements.lock": b"pytest==8.4.2\n",
            "payload/runtime/docker/dev/entrypoint.sh": b"#!/bin/sh\n",
            "payload/runtime/docker/dev/dev-env.sh": b"#!/bin/sh\n",
            "payload/runtime/docker/shared/robotpkg.asc": b"public key\n",
            "payload/runtime/docker/setup/app/elesim_setup/__init__.py": b"",
            "payload/runtime/common/protocol/elesim_protocol/__init__.py": b"",
            "payload/runtime/common/elesim_interfaces/action/RunOperatorWorkflow.action": b"",
            "payload/runtime/docker/pilot/app/elesim_pilot/main.py": b"def main(): pass\n",
            "payload/config/pilot/perception/detector.yolo.example.json": b"{}\n",
            "payload/config/pilot/runtime.public.example.yaml": b"public: true\n",
            "payload/config/sim/runtime.public.example.yaml": b"public: true\n",
            "payload/config/ui/public.example.yaml": b"public: true\n",
            "payload/config/robot/public.example.yaml": b"public: true\n",
            "payload/data/models/assemblies/zed-mini/bundle.json": b"{}\n",
            "payload/data/models/assemblies/d435/bundle.json": b"{}\n",
            "workbench/tests/apps/pilot/test_dummy.py": b"raise AssertionError\n",
            "workbench/tests/setup/test_dummy.py": b"raise AssertionError\n",
            "workbench/research/dummy.bin": b"research-only\n",
            "workbench/tools/setup_preview.py": b"raise AssertionError\n",
            "docs/README.md": b"repository-only docs\n",
            "payload/runtime/docker/sim/app/elesim_sim/rl/runner.py": b"# generic RL runner\n",
            "workbench/research/experiments/wrap_grasp/train.py": b"raise AssertionError\n",
        },
    )
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        _URLSequence(_Response(payload)),
    )

    root = download_source("https://archives.example/elesim.tar.gz", tmp_path)

    assert (root / "payload/runtime/docker/dev/Dockerfile").is_file()
    assert (root / "payload/runtime/docker/dev/requirements.lock").is_file()
    assert (root / "payload/runtime/docker/dev/entrypoint.sh").is_file()
    assert (root / "payload/runtime/docker/dev/dev-env.sh").is_file()
    assert (root / "payload/runtime/docker/shared/robotpkg.asc").is_file()
    assert (root / "payload/runtime/docker/setup/app/elesim_setup/__init__.py").is_file()
    assert (root / "payload/runtime/common/protocol/elesim_protocol/__init__.py").is_file()
    assert (
        root / "payload/runtime/common/elesim_interfaces/action/RunOperatorWorkflow.action"
    ).is_file()
    assert (root / "payload/runtime/docker/pilot/app/elesim_pilot/main.py").is_file()
    assert (root / "payload/config/pilot/perception/detector.yolo.example.json").is_file()
    assert not (root / "payload/config/pilot/runtime.public.example.yaml").exists()
    assert not (root / "payload/config/sim/runtime.public.example.yaml").exists()
    assert not (root / "payload/config/ui/public.example.yaml").exists()
    assert not (root / "payload/config/robot/public.example.yaml").exists()
    assert (root / "payload/data/models/assemblies/zed-mini/bundle.json").is_file()
    assert (root / "payload/data/models/assemblies/d435/bundle.json").is_file()
    assert not (root / "workbench/tests/apps/pilot").exists()
    assert not (root / "workbench/tests/setup").exists()
    assert not (root / "workbench/research").exists()
    assert not (root / "workbench/tools/setup_preview.py").exists()
    assert not (root / "docs").exists()
    assert (root / "payload/runtime/docker/sim/app/elesim_sim/rl/runner.py").is_file()
    assert not (root / "workbench/research/experiments/wrap_grasp/train.py").exists()


def test_download_source_validates_completed_snapshot_with_conditional_get(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = _archive_payload(tmp_path)
    opener = _URLSequence(
        _Response(
            payload,
            headers={
                "ETag": '"revision-1"',
                "Last-Modified": "Fri, 24 Jul 2026 00:00:00 GMT",
            },
        ),
        _Response(status=304),
    )
    monkeypatch.setattr(urllib.request, "urlopen", opener)
    url = "https://archives.example/elesim.tar.gz"

    first = download_source(url, tmp_path)
    second = download_source(url, tmp_path)

    assert second == first
    assert _headers(opener.requests[0]) == {}
    assert _headers(opener.requests[1]) == {
        "if-none-match": '"revision-1"',
        "if-modified-since": "Fri, 24 Jul 2026 00:00:00 GMT",
    }


def test_download_source_replaces_legacy_snapshot_outside_install_boundary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = _archive_payload(tmp_path)
    opener = _URLSequence(
        _Response(payload, headers={"ETag": '"revision-1"'}),
        _Response(status=304),
        _Response(payload, headers={"ETag": '"revision-1"'}),
    )
    monkeypatch.setattr(urllib.request, "urlopen", opener)
    url = "https://archives.example/elesim.tar.gz"
    first = download_source(url, tmp_path)
    source_only = first / "workbench/research/source-only.txt"
    source_only.parent.mkdir(parents=True)
    source_only.write_text("source-only\n", encoding="utf-8")
    (first / "tests").mkdir()

    second = download_source(url, tmp_path)

    assert second == first
    assert not (second / "workbench").exists()
    assert not (second / "tests").exists()
    assert _headers(opener.requests[1]) == {"if-none-match": '"revision-1"'}
    assert _headers(opener.requests[2]) == {}


def test_download_source_handles_real_urllib_304_and_closes_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    url = "https://archives.example/elesim.tar.gz"
    error_body = io.BytesIO()
    not_modified = urllib.error.HTTPError(
        url,
        304,
        "Not Modified",
        {"ETag": '"revision-1"'},
        error_body,
    )
    opener = _URLSequence(
        _Response(_archive_payload(tmp_path), headers={"ETag": '"revision-1"'}),
        not_modified,
    )
    monkeypatch.setattr(urllib.request, "urlopen", opener)

    first = download_source(url, tmp_path)
    second = download_source(url, tmp_path)

    assert second == first
    assert error_body.closed


def test_archive_retries_transient_errors(tmp_path, monkeypatch):
    import socket
    url = "https://example.test/archive?secret=private"
    body = io.BytesIO()
    opener = _URLSequence(
        urllib.error.URLError(socket.gaierror(socket.EAI_AGAIN, "temporary DNS failure")),
        urllib.error.HTTPError(url, 502, "Bad Gateway", {}, body),
        _Response(b"valid"),
    )
    delays = []
    monkeypatch.setattr(bootstrap_module.time, "sleep", delays.append)
    monkeypatch.setattr(urllib.request, "urlopen", opener)
    archive = tmp_path / "archive"
    bootstrap_module._download_archive(url, archive, validators={"etag": "old"})
    assert delays == [2, 4] and body.closed
    assert archive.read_bytes() == b"valid"
    assert all(r.get_header("If-none-match") == "old" for r in opener.requests)


def test_download_source_wraps_interrupted_response_body(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(bootstrap_module.time, "sleep", lambda _: None)
    opener = _URLSequence(*(_BrokenResponse() for _ in range(4)))
    monkeypatch.setattr(urllib.request, "urlopen", opener)
    url = "https://archives.example/elesim.tar.gz"

    with pytest.raises(BootstrapError, match="IncompleteRead"):
        download_source(url, tmp_path)

    cache = tmp_path / "sources-v2" / hashlib.sha256(url.encode()).hexdigest()
    assert not (cache / "current.json").exists()


def test_download_source_publishes_changed_codeload_commit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first_commit = "1" * 40
    second_commit = "2" * 40
    opener = _URLSequence(
        _Response(
            _archive_payload(
                tmp_path,
                root="elesim-one",
                project=b'[project]\nversion = "0.2.0"\n',
                commit=first_commit,
            ),
            headers={"ETag": '"one"'},
        ),
        _Response(
            _archive_payload(
                tmp_path,
                root="elesim-two",
                project=b'[project]\nversion = "0.2.1"\n',
                commit=second_commit,
            ),
            headers={"ETag": '"two"'},
        ),
    )
    monkeypatch.setattr(urllib.request, "urlopen", opener)
    url = "https://codeload.github.com/owner/elesim/tar.gz/refactoring"

    first = download_source(url, tmp_path, ref="refactoring")
    second = download_source(url, tmp_path, ref="refactoring")

    assert first.parent.name == f"git-{first_commit}"
    assert second.parent.name == f"git-{second_commit}"
    assert first != second
    assert _headers(opener.requests[1])["if-none-match"] == '"one"'


def test_download_source_rejects_incomplete_same_revision_archive(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    commit = "1" * 40
    valid = _archive_payload(tmp_path, root="elesim-valid", commit=commit)
    invalid_path = tmp_path / "invalid.tgz"
    _archive(
        invalid_path,
        {"elesim-invalid/payload/runtime/docker/setup/app/pyproject.toml": b"[project]\n"},
        commit=commit,
    )
    opener = _URLSequence(
        _Response(valid, headers={"ETag": '"one"'}),
        _Response(invalid_path.read_bytes(), headers={"ETag": '"two"'}),
    )
    monkeypatch.setattr(urllib.request, "urlopen", opener)
    url = "https://codeload.github.com/owner/elesim/tar.gz/refactoring"
    first = download_source(url, tmp_path, ref="refactoring")

    with pytest.raises(BootstrapError, match="missing required setup files"):
        download_source(url, tmp_path, ref="refactoring")

    assert first.is_dir()


def test_download_source_fails_closed_instead_of_using_stale_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    opener = _URLSequence(
        _Response(_archive_payload(tmp_path), headers={"ETag": '"one"'}),
        urllib.error.URLError("network unavailable"),
    )
    monkeypatch.setattr(urllib.request, "urlopen", opener)
    url = "https://archives.example/elesim.tar.gz"
    cached = download_source(url, tmp_path)

    with pytest.raises(BootstrapError, match="network unavailable"):
        download_source(url, tmp_path)

    assert cached.is_dir()


def test_download_source_refresh_uses_unconditional_request(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = _archive_payload(tmp_path)
    opener = _URLSequence(
        _Response(payload, headers={"ETag": '"one"'}),
        _Response(payload, headers={"ETag": '"two"'}),
    )
    monkeypatch.setattr(urllib.request, "urlopen", opener)
    url = "https://archives.example/elesim.tar.gz"
    download_source(url, tmp_path)

    download_source(url, tmp_path, refresh=True)

    assert _headers(opener.requests[1]) == {}


def test_download_source_refresh_repairs_existing_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = _archive_payload(tmp_path)
    opener = _URLSequence(_Response(payload), _Response(payload))
    monkeypatch.setattr(urllib.request, "urlopen", opener)
    url = "https://archives.example/elesim.tar.gz"
    first = download_source(url, tmp_path)
    contract = first / "installer/bootstrap-contract.json"
    contract.unlink()

    refreshed = download_source(url, tmp_path, refresh=True)

    assert refreshed == first
    assert contract.is_file()


def test_download_source_repairs_cached_snapshot_missing_native_arm(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    commit = "a" * 40
    payload = _archive_payload(tmp_path, commit=commit)
    opener = _URLSequence(
        _Response(payload, headers={"ETag": '"same-commit"'}),
        _Response(status=304),
        _Response(payload, headers={"ETag": '"same-commit"'}),
    )
    monkeypatch.setattr(urllib.request, "urlopen", opener)
    url = f"https://codeload.github.com/owner/elesim/tar.gz/{commit}"
    first = download_source(url, tmp_path, ref=commit)
    shutil.rmtree(first / "payload/runtime/native/robot/native_arm")

    repaired = download_source(url, tmp_path, ref=commit)

    assert repaired == first
    bootstrap_module._validate_source_snapshot(repaired)
    assert _headers(opener.requests[1]) == {"if-none-match": '"same-commit"'}
    assert _headers(opener.requests[2]) == {}


def test_download_source_without_validators_downloads_on_every_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = _archive_payload(tmp_path)
    opener = _URLSequence(_Response(payload), _Response(payload))
    monkeypatch.setattr(urllib.request, "urlopen", opener)
    url = "https://archives.example/elesim.tar.gz"

    first = download_source(url, tmp_path)
    first_inode = first.stat().st_ino
    second = download_source(url, tmp_path)

    assert second == first
    assert second.stat().st_ino == first_inode
    assert len(opener.requests) == 2
    assert _headers(opener.requests[1]) == {}


def test_download_source_reuses_full_commit_without_network(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    commit = "a" * 40
    opener = _URLSequence(
        _Response(
            _archive_payload(tmp_path, commit=commit),
            headers={"ETag": '"one"'},
        )
    )
    monkeypatch.setattr(urllib.request, "urlopen", opener)
    url = f"https://codeload.github.com/owner/elesim/tar.gz/{commit}"

    first = download_source(url, tmp_path, ref=commit)
    second = download_source(url, tmp_path, ref=commit)

    assert second == first
    assert len(opener.requests) == 1


def test_download_source_rejects_wrong_archive_for_immutable_commit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requested = "a" * 40
    returned = "b" * 40
    opener = _URLSequence(
        _Response(_archive_payload(tmp_path, commit=returned))
    )
    monkeypatch.setattr(urllib.request, "urlopen", opener)
    url = f"https://codeload.github.com/owner/elesim/tar.gz/{requested}"

    with pytest.raises(BootstrapError, match="immutable commit"):
        download_source(url, tmp_path, ref=requested)


def test_download_source_refresh_rejects_unexpected_304(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    opener = _URLSequence(_Response(status=304))
    monkeypatch.setattr(urllib.request, "urlopen", opener)

    with pytest.raises(BootstrapError, match="without a conditional request"):
        download_source(
            "https://archives.example/elesim.tar.gz",
            tmp_path,
            refresh=True,
        )


def test_download_source_retries_unconditionally_after_304_for_incomplete_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first_payload = _archive_payload(tmp_path, root="elesim-one")
    second_payload = _archive_payload(tmp_path, root="elesim-two")
    opener = _URLSequence(
        _Response(first_payload, headers={"ETag": '"one"'}),
        _Response(status=304),
        _Response(second_payload, headers={"ETag": '"two"'}),
    )
    monkeypatch.setattr(urllib.request, "urlopen", opener)
    url = "https://archives.example/elesim.tar.gz"
    first = download_source(url, tmp_path)
    (first / "payload/runtime/docker/setup/app/pyproject.toml").unlink()

    recovered = download_source(url, tmp_path)

    assert recovered.name == "elesim-two"
    assert _headers(opener.requests[1]) == {"if-none-match": '"one"'}
    assert _headers(opener.requests[2]) == {}


def test_download_source_ignores_corrupt_index_and_downloads_unconditionally(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = _archive_payload(tmp_path)
    opener = _URLSequence(
        _Response(payload, headers={"ETag": '"one"'}),
        _Response(payload, headers={"ETag": '"two"'}),
    )
    monkeypatch.setattr(urllib.request, "urlopen", opener)
    url = "https://archives.example/elesim.tar.gz"
    download_source(url, tmp_path)
    index = (
        tmp_path
        / "sources-v2"
        / hashlib.sha256(url.encode()).hexdigest()
        / "current.json"
    )
    index.write_text("{not-json", encoding="utf-8")

    download_source(url, tmp_path)

    assert _headers(opener.requests[1]) == {}


@pytest.mark.parametrize("root_name", ("..", "/", "."))
def test_snapshot_root_rejects_cache_path_escape(
    tmp_path: Path,
    root_name: str,
) -> None:
    cache = tmp_path / "cache"
    revision = f"git-{'a' * 40}"
    snapshot = cache / "snapshots" / revision
    snapshot.mkdir(parents=True)
    (snapshot / ".elesim-source-complete").write_text(
        root_name + "\n",
        encoding="utf-8",
    )
    index = {
        "schema_version": 1,
        "revision": revision,
        "root_name": root_name,
        "archive_sha256": "0" * 64,
    }

    assert _snapshot_root(cache, index) is None


def test_snapshot_root_rejects_symlinked_revision_directory(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    revision = f"git-{'a' * 40}"
    root_name = "elesim-main"
    outside_snapshot = tmp_path / "outside"
    _write_valid_snapshot(outside_snapshot, root_name)
    snapshots = cache / "snapshots"
    snapshots.mkdir(parents=True)
    (snapshots / revision).symlink_to(outside_snapshot, target_is_directory=True)
    index = {
        "schema_version": 1,
        "revision": revision,
        "root_name": root_name,
        "archive_sha256": "0" * 64,
    }

    assert _snapshot_root(cache, index) is None


def test_snapshot_root_rejects_symlinked_snapshots_directory(
    tmp_path: Path,
) -> None:
    cache = tmp_path / "cache"
    cache.mkdir()
    revision = f"git-{'a' * 40}"
    root_name = "elesim-main"
    outside_snapshots = tmp_path / "outside-snapshots"
    _write_valid_snapshot(outside_snapshots / revision, root_name)
    (cache / "snapshots").symlink_to(
        outside_snapshots,
        target_is_directory=True,
    )
    index = {
        "schema_version": 1,
        "revision": revision,
        "root_name": root_name,
        "archive_sha256": "0" * 64,
    }

    assert _snapshot_root(cache, index) is None


def test_download_source_rejects_symlinked_snapshots_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    url = "https://archives.example/elesim.tar.gz"
    cache = (
        tmp_path
        / "sources-v2"
        / hashlib.sha256(url.encode()).hexdigest()
    )
    cache.mkdir(parents=True)
    outside_snapshots = tmp_path / "outside-snapshots"
    outside_snapshots.mkdir()
    (cache / "snapshots").symlink_to(
        outside_snapshots,
        target_is_directory=True,
    )
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        _URLSequence(_Response(_archive_payload(tmp_path))),
    )

    with pytest.raises(BootstrapError, match="must not be a symlink"):
        download_source(url, tmp_path)

    assert not tuple(outside_snapshots.iterdir())


def test_download_source_custom_archive_uses_digest_not_forged_pax_commit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = _archive_payload(tmp_path, commit="f" * 40)
    opener = _URLSequence(_Response(payload))
    monkeypatch.setattr(urllib.request, "urlopen", opener)

    root = download_source("https://archives.example/custom.tgz", tmp_path)

    assert root.parent.name == f"sha256-{hashlib.sha256(payload).hexdigest()}"


def test_download_source_serializes_same_url_workers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payloads = (
        _archive_payload(tmp_path, root="elesim-one"),
        _archive_payload(tmp_path, root="elesim-two"),
    )
    first_entered = threading.Event()
    release_first = threading.Event()
    second_entered = threading.Event()
    state_lock = threading.Lock()
    call_count = 0

    def fake_download(
        _url: str,
        archive: Path,
        *,
        validators: dict[str, str],
    ) -> tuple[int, None, None, str]:
        nonlocal call_count
        assert validators == {}
        with state_lock:
            call_count += 1
            current = call_count
        if current == 1:
            first_entered.set()
            assert release_first.wait(timeout=5)
        else:
            second_entered.set()
        payload = payloads[current - 1]
        archive.write_bytes(payload)
        return 200, None, None, hashlib.sha256(payload).hexdigest()

    monkeypatch.setattr(bootstrap_module, "_download_archive", fake_download)
    url = "https://archives.example/elesim.tar.gz"
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        first_future = executor.submit(download_source, url, tmp_path)
        assert first_entered.wait(timeout=5)
        second_future = executor.submit(download_source, url, tmp_path)
        assert not second_entered.wait(timeout=0.1)
        release_first.set()
        first = first_future.result(timeout=5)
        second = second_future.result(timeout=5)

    assert second_entered.is_set()
    assert first.name == "elesim-one"
    assert second.name == "elesim-two"
    assert first != second
    url_cache = (
        tmp_path
        / "sources-v2"
        / hashlib.sha256(url.encode()).hexdigest()
    )
    current = json.loads((url_cache / "current.json").read_text(encoding="utf-8"))
    assert current["root_name"] == "elesim-two"


def test_index_write_failure_preserves_previous_current_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    opener = _URLSequence(
        _Response(
            _archive_payload(tmp_path, root="elesim-one"),
            headers={"ETag": '"one"'},
        ),
        _Response(
            _archive_payload(tmp_path, root="elesim-two"),
            headers={"ETag": '"two"'},
        ),
    )
    monkeypatch.setattr(urllib.request, "urlopen", opener)
    url = "https://archives.example/elesim.tar.gz"
    first = download_source(url, tmp_path)
    index_path = (
        tmp_path
        / "sources-v2"
        / hashlib.sha256(url.encode()).hexdigest()
        / "current.json"
    )
    previous_index = index_path.read_bytes()

    def fail_index_write(_path: Path, _value: dict[str, object]) -> None:
        raise OSError("injected index failure")

    monkeypatch.setattr(bootstrap_module, "_atomic_write_json", fail_index_write)
    with pytest.raises(OSError, match="injected index failure"):
        download_source(url, tmp_path)

    assert index_path.read_bytes() == previous_index
    assert first.is_dir()


def test_atomic_index_replace_failure_preserves_previous_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    index = tmp_path / "current.json"
    index.write_text('{"old": true}\n', encoding="utf-8")
    original_replace = os.replace

    def fail_target_replace(source: str | os.PathLike[str], destination: str | os.PathLike[str]) -> None:
        if Path(destination) == index:
            raise OSError("injected replace failure")
        original_replace(source, destination)

    monkeypatch.setattr(os, "replace", fail_target_replace)

    with pytest.raises(OSError, match="injected replace failure"):
        _atomic_write_json(index, {"new": True})

    assert index.read_text(encoding="utf-8") == '{"old": true}\n'
    assert not tuple(tmp_path.glob(".current.json.*"))


def test_bootstrap_contract_and_executing_file_must_match(tmp_path: Path) -> None:
    source = tmp_path / "source"
    setup = source / "installer"
    setup.mkdir(parents=True)
    contract = {
        "schema_version": 1,
        "bootstrap_api": 1,
        "required_commands": ["wizard", "gui", "install", "update", "status"],
    }
    (setup / "bootstrap-contract.json").write_text(json.dumps(contract), encoding="utf-8")
    executing = tmp_path / "bootstrap.py"
    executing.write_text("same generation\n", encoding="utf-8")
    (setup / "bootstrap.py").write_text("same generation\n", encoding="utf-8")

    assert validate_bootstrap_contract(source) == contract
    validate_bootstrap_generation(source, executing_file=executing)

    (setup / "bootstrap.py").write_text("moved branch\n", encoding="utf-8")
    with pytest.raises(BootstrapError, match="branch moved"):
        validate_bootstrap_generation(source, executing_file=executing)


def test_bootstrap_generation_auto_check_requires_shell_marker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    setup = tmp_path / "installer"
    setup.mkdir(parents=True)
    (setup / "bootstrap.py").write_text("different generation\n", encoding="utf-8")

    monkeypatch.delenv("ELESIM_VERIFY_BOOTSTRAP_SOURCE", raising=False)
    validate_bootstrap_generation(tmp_path)
    monkeypatch.setenv("ELESIM_VERIFY_BOOTSTRAP_SOURCE", "1")
    with pytest.raises(BootstrapError, match="branch moved"):
        validate_bootstrap_generation(tmp_path)


def test_bootstrap_repairs_cached_venv_without_pip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, ...]] = []

    def fake_run(command: tuple[str, ...], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(command)
        if "pip" in command and "--version" in command:
            # The first probe sees the incomplete venv; the final probe sees
            # the pip installed by ensurepip.
            return subprocess.CompletedProcess(command, 0 if len(calls) == 3 else 1)
        if "ensurepip" in command:
            return subprocess.CompletedProcess(command, 0)
        raise AssertionError(command)

    monkeypatch.setattr(bootstrap_module.subprocess, "run", fake_run)
    _ensure_bootstrap_pip(tmp_path / "bin/python")

    assert calls == [
        (str(tmp_path / "bin/python"), "-m", "pip", "--version"),
        (str(tmp_path / "bin/python"), "-m", "ensurepip", "--upgrade"),
        (str(tmp_path / "bin/python"), "-m", "pip", "--version"),
    ]


def test_bootstrap_reports_missing_venv_package_when_ensurepip_is_unavailable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_run(command: tuple[str, ...], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        if "ensurepip" in command:
            return subprocess.CompletedProcess(
                command,
                1,
                stderr="No module named ensurepip",
            )
        return subprocess.CompletedProcess(command, 1, stderr="No module named pip")

    monkeypatch.setattr(bootstrap_module.subprocess, "run", fake_run)
    with pytest.raises(BootstrapError, match="python3-venv|ensurepip"):
        _ensure_bootstrap_pip(tmp_path / "bin/python")

@pytest.mark.parametrize(
    "field, invalid, reason",
    [
        ("schema_version", 2, "Unsupported bootstrap contract schema"),
        ("bootstrap_api", 2, "Incompatible bootstrap API"),
        ("required_commands", ["wizard", "install", "status"], "Required setup commands differ"),
    ],
)
def test_bootstrap_contract_rejects_incompatible_generation(tmp_path, field, invalid, reason):
    contract = json.loads(_minimal_snapshot_members()["installer/bootstrap-contract.json"])
    contract[field] = invalid
    setup = tmp_path / "installer"
    setup.mkdir(parents=True)
    (setup / "bootstrap-contract.json").write_text(json.dumps(contract), encoding="utf-8")

    with pytest.raises(BootstrapError, match=reason):
        validate_bootstrap_contract(tmp_path)


def test_bootstrap_contract_is_required(tmp_path: Path) -> None:
    with pytest.raises(BootstrapError, match="missing bootstrap-contract"):
        validate_bootstrap_contract(tmp_path)


def test_gui_and_automation_do_not_require_a_controlling_terminal() -> None:
    assert needs_controlling_terminal(("gui",)) is False
    assert needs_controlling_terminal(("install", "--profile", "compute")) is False
    assert needs_controlling_terminal(("status",)) is False
    assert needs_controlling_terminal(("wizard",)) is True


def test_setup_preflight_ignores_inherited_maintenance_pythonpath(tmp_path, monkeypatch):
    shadow = tmp_path / "old-maintenance"
    shadow.mkdir()
    (shadow / "json.py").write_text("raise RuntimeError('old maintenance import')\n")
    executable = tmp_path / "elesim-setup"
    executable.write_text(f"#!{sys.executable}\nimport json\nprint(json.dumps({{'gui': True}}))\n")
    executable.chmod(0o755)
    monkeypatch.setenv("PYTHONPATH", str(shadow))

    bootstrap_module.preflight_setup(executable)
    assert "PYTHONPATH" not in bootstrap_module._setup_environment()


def test_setup_preflight_preserves_actual_startup_error(tmp_path):
    executable = tmp_path / "elesim-setup"
    executable.write_text(f"#!{sys.executable}\nraise RuntimeError('specific setup failure')\n")
    executable.chmod(0o755)
    with pytest.raises(BootstrapError, match="specific setup failure"):
        bootstrap_module.preflight_setup(executable)


def test_gui_setup_arguments_preserve_trusted_repository_and_ref() -> None:
    assert setup_arguments((), repository="owner/fork", ref="feature") == [
        "gui",
        "--repository",
        "owner/fork",
        "--ref",
        "feature",
    ]
    assert setup_arguments(
        ("gui", "--host", "0.0.0.0"),
        repository="owner/fork",
        ref="feature",
    ) == [
        "gui",
        "--host",
        "0.0.0.0",
        "--repository",
        "owner/fork",
        "--ref",
        "feature",
    ]
    assert setup_arguments(
        ("--state", "/tmp/state.json", "gui", "--host", "0.0.0.0"),
        repository="owner/fork",
        ref="feature",
    ) == [
        "--state",
        "/tmp/state.json",
        "gui",
        "--host",
        "0.0.0.0",
        "--repository",
        "owner/fork",
        "--ref",
        "feature",
    ]
    assert setup_arguments(
        ("install", "--dry-run"),
        repository="owner/fork",
        ref="feature",
    ) == ["install", "--dry-run"]


def test_main_forwards_trusted_gui_source_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_root = tmp_path / "source"
    source_root.mkdir()
    executable = tmp_path / "elesim-setup"
    download_call: dict[str, object] = {}
    commands: list[tuple[str, ...]] = []
    setup_environments: list[dict[str, str]] = []

    def fake_download(
        url: str,
        cache_root: Path,
        *,
        refresh: bool,
        ref: str | None,
    ) -> Path:
        download_call.update(
            url=url,
            cache_root=cache_root,
            refresh=refresh,
            ref=ref,
        )
        return source_root

    def fake_run(
        command: tuple[str, ...],
        **kwargs: object,
    ) -> subprocess.CompletedProcess[str]:
        commands.append(tuple(command))
        environment = kwargs.get("env")
        if isinstance(environment, dict):
            setup_environments.append(dict(environment))
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(bootstrap_module, "download_source", fake_download)
    monkeypatch.setattr(bootstrap_module, "validate_bootstrap_contract", lambda _root: {})
    monkeypatch.setattr(bootstrap_module, "validate_bootstrap_generation", lambda _root: None)
    monkeypatch.setattr(
        bootstrap_module,
        "_validated_source_revision",
        lambda _cache, _url, _root: "git-" + "a" * 40,
    )
    monkeypatch.setattr(
        bootstrap_module,
        "prepare_bootstrap_venv",
        lambda _root, _cache: executable,
    )
    monkeypatch.setattr(bootstrap_module, "preflight_setup", lambda _executable: None)
    monkeypatch.setattr(bootstrap_module.subprocess, "run", fake_run)

    result = bootstrap_module.main(
        (
            "--repo",
            "owner/fork",
            "--ref",
            "feature",
            "--cache",
            str(tmp_path / "cache"),
            "--state",
            str(tmp_path / "state.json"),
            "gui",
            "--host",
            "127.0.0.1",
        )
    )

    assert result == 0
    assert download_call["url"] == (
        "https://codeload.github.com/owner/fork/tar.gz/feature"
    )
    assert download_call["ref"] == "feature"
    assert commands == [
        (
            str(executable),
            "--source-root",
            str(source_root),
            "--state",
            str(tmp_path / "state.json"),
            "gui",
            "--host",
            "127.0.0.1",
            "--repository",
            "owner/fork",
            "--ref",
            "feature",
        )
    ]
    assert setup_environments[-1]["ELESIM_SOURCE_REVISION"] == "git-" + "a" * 40


def test_bootstrap_revision_handoff_overwrites_stale_value_and_ignores_forged_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    invocation = tmp_path / "install"
    maintenance = invocation / "maintenance"
    maintenance.mkdir(parents=True)
    handoff = maintenance / ".bootstrap-source-revision"
    handoff.write_text("git-" + "f" * 40 + "\n", encoding="ascii")
    monkeypatch.setenv("ELESIM_INVOCATION_DIR", str(invocation))
    monkeypatch.setenv("ELESIM_SOURCE_REVISION_FILE", str(handoff))
    monkeypatch.setenv("ELESIM_SOURCE_REVISION", "git-" + "f" * 40)

    _write_source_revision_handoff("git-" + "a" * 40)

    assert handoff.read_text(encoding="ascii") == "git-" + "a" * 40 + "\n"
    assert (handoff.stat().st_mode & 0o777) == 0o600


def test_bootstrap_revision_handoff_rejects_forged_destination(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ELESIM_INVOCATION_DIR", str(tmp_path / "install"))
    monkeypatch.setenv("ELESIM_SOURCE_REVISION_FILE", str(tmp_path / "forged"))

    with pytest.raises(BootstrapError, match="handoff path"):
        _write_source_revision_handoff("git-" + "a" * 40)


def test_failed_shell_download_preserves_previous_bootstrap(tmp_path: Path) -> None:
    script = Path(__file__).resolve().parents[3] / "installer/install.sh"
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    docker = fake_bin / "docker"
    docker.write_text(
        "#!/bin/sh\n"
        "case $1:$2 in\n"
        "  context:show) echo default ;;\n"
        "  context:inspect) echo unix:///var/run/docker.sock ;;\n"
        "esac\n",
        encoding="utf-8",
    )
    docker.chmod(0o755)
    sleep = fake_bin / "sleep"
    sleep.write_text('#!/bin/sh\necho "delay=$1" >&2\n')
    sleep.chmod(0o755)
    curl = fake_bin / "curl"
    curl.write_text("""#!/bin/sh
while [ "$1" != "-o" ]; do shift; done
if [ ! -s "$2" ]; then
  printf partial > "$2"
  printf 000
  exit 6
fi
printf 502
exit 22
""", encoding="utf-8")
    curl.chmod(0o755)
    home = tmp_path / "home"
    cache = home / ".cache/elesim/setup"
    cache.mkdir(parents=True)
    bootstrap = cache / "bootstrap.py"
    bootstrap.write_text("known good\n", encoding="utf-8")
    environment = os.environ.copy()
    environment.pop("DOCKER_HOST", None)
    environment.update(
        HOME=str(home),
        PATH=os.pathsep.join((str(fake_bin), environment["PATH"])),
        ELESIM_CACHE_DIR=str(cache),
        ELESIM_NO_OPEN="1",
    )

    completed = subprocess.run(
        ("bash", str(script)),
        cwd=tmp_path,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )

    assert completed.returncode == 22, completed.stdout
    assert "curl 6 HTTP 000" in completed.stdout
    assert completed.stdout.count("curl 22 HTTP 502") == 2
    log, = cache.glob("bootstrap-download.*.log")
    assert str(log) in completed.stdout and log.stat().st_mode & 0o777 == 0o600
    assert "role=setup stage=bootstrap-download curl_exit=22 HTTP=502 attempt=4/4" in log.read_text()
    assert [line for line in completed.stdout.splitlines() if line.startswith("delay=")] == [
        "delay=2", "delay=4", "delay=8",
    ]
    assert bootstrap.read_text(encoding="utf-8") == "known good\n"
    assert not tuple(cache.glob(".bootstrap.py.*"))


def test_bootstrap_reports_selected_docker_backend_and_tailscale_interfaces() -> None:
    script = (Path(__file__).resolve().parents[3] / "installer/install.sh").read_text(
        encoding="utf-8"
    )

    # The bootstrap keeps the selected Docker command in an array so a
    # temporary sudo fallback is handled without reparsing shell text.
    assert "info_format='{{.Name}}|{{.ID}}|{{.MemTotal}}'" in script
    assert 'elesim_query_docker info --format "$info_format"' in script
    assert "context show" in script
    assert "context inspect" in script
    assert "DOCKER_HOST overrides are not supported" in script
    assert "ssh://*|tcp://*" in script
    assert "docker_backend_kind=\"docker-desktop\"" in script
    assert "^tailscale[0-9]+$" in script
    assert "ELESIM_HOST_TAILSCALE_INTERFACES" in script
    assert "kernel-mode Tailscale runtime sidecar" not in script
    assert "ELESIM_HOST_DOCKER_BACKEND" in script
    assert "ELESIM_HOST_DOCKER_CONTEXT" in script
    assert "ELESIM_HOST_DOCKER_ENGINE_ID" in script
    assert "ELESIM_HOST_DOCKER_ENDPOINT" in script
    assert "ELESIM_HOST_DOCKER_HOST_OVERRIDE" in script


def test_shell_bootstrap_rejects_docker_host_override(tmp_path: Path) -> None:
    script = Path(__file__).resolve().parents[3] / "installer/install.sh"
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    docker = fake_bin / "docker"
    docker.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    docker.chmod(0o755)
    home = tmp_path / "home"
    home.mkdir()
    environment = os.environ.copy()
    environment.update(
        HOME=str(home),
        PATH=os.pathsep.join((str(fake_bin), environment["PATH"])),
        DOCKER_HOST="tcp://docker.example:2376",
        ELESIM_CACHE_DIR=str(home / ".cache/elesim/setup"),
        ELESIM_NO_OPEN="1",
    )

    completed = subprocess.run(
        ("bash", str(script)),
        cwd=tmp_path,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )

    assert completed.returncode != 0
    assert "DOCKER_HOST overrides are not supported" in completed.stdout


def test_shell_bootstrap_rejects_remote_docker_context(tmp_path: Path) -> None:
    script = Path(__file__).resolve().parents[3] / "installer/install.sh"
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    docker = fake_bin / "docker"
    docker.write_text(
        "#!/bin/sh\n"
        "case \"$*\" in\n"
        "  info|'compose version') exit 0 ;;\n"
        "  'info --format {{.Name}}|{{.ID}}|{{.MemTotal}}') printf 'remote-engine|remote-id|8192\\n' ;;\n"
        "  'context show') printf 'research-server\\n' ;;\n"
        "  context\\ inspect*) printf 'ssh://docker.example/run/docker.sock\\n' ;;\n"
        "esac\n",
        encoding="utf-8",
    )
    docker.chmod(0o755)
    home = tmp_path / "home"
    home.mkdir()
    environment = os.environ.copy()
    environment.pop("DOCKER_HOST", None)
    environment.update(
        HOME=str(home),
        PATH=os.pathsep.join((str(fake_bin), environment["PATH"])),
        ELESIM_CACHE_DIR=str(home / ".cache/elesim/setup"),
        ELESIM_NO_OPEN="1",
    )

    completed = subprocess.run(
        ("bash", str(script)),
        cwd=tmp_path,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )

    assert completed.returncode != 0
    assert "remote Docker contexts are not supported" in completed.stdout
    assert "ssh://docker.example/run/docker.sock" in completed.stdout


def test_shell_forwards_custom_archive_without_exposing_it_in_docker_argv(
    tmp_path: Path,
) -> None:
    script = Path(__file__).resolve().parents[3] / "installer/install.sh"
    bootstrap_source = Path(__file__).resolve().parents[3] / "installer/bootstrap.py"
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    curl = fake_bin / "curl"
    curl.write_text(
        "#!/bin/sh\n"
        "output=\n"
        "while [ \"$#\" -gt 0 ]; do\n"
        "  if [ \"$1\" = \"-o\" ]; then\n"
        "    shift\n"
        "    output=$1\n"
        "  fi\n"
        "  shift\n"
        "done\n"
        "cp \"$FAKE_BOOTSTRAP_SOURCE\" \"$output\"\n",
        encoding="utf-8",
    )
    curl.chmod(0o755)
    docker = fake_bin / "docker"
    docker.write_text(
        "#!/bin/sh\n"
        "if [ \"$1\" = context ] && [ \"$2\" = show ]; then\n"
        "  printf 'default\\n'\n"
        "  exit 0\n"
        "fi\n"
        "if [ \"$1\" = context ] && [ \"$2\" = inspect ]; then\n"
        "  printf 'unix:///var/run/docker.sock\\n'\n"
        "  exit 0\n"
        "fi\n"
        "case \"$1\" in\n"
        "  info|compose) exit 0 ;;\n"
        "esac\n"
        "if [ \"$1\" = \"--config\" ]; then\n"
        "  cp \"$2/config.json\" \"$DOCKER_LOG.config\"\n"
        "fi\n"
        "printf '%s\\n' \"$@\" >\"$DOCKER_LOG.args\"\n"
        "while [ \"$#\" -gt 0 ]; do\n"
        "  if [ \"$1\" = \"--env-file\" ]; then\n"
        "    shift\n"
        "    cp \"$1\" \"$DOCKER_LOG.env\"\n"
        "  fi\n"
        "  shift\n"
        "done\n",
        encoding="utf-8",
    )
    docker.chmod(0o755)
    home = tmp_path / "home"
    home.mkdir()
    docker_log = tmp_path / "docker"
    archive_url = "https://archives.example/elesim.tgz?token=secret"
    environment = os.environ.copy()
    environment.pop("DOCKER_HOST", None)
    environment.update(
        HOME=str(home),
        PATH=os.pathsep.join((str(fake_bin), environment["PATH"])),
        ELESIM_CACHE_DIR=str(home / ".cache/elesim/setup"),
        ELESIM_NO_OPEN="1",
        ELESIM_ARCHIVE_URL=archive_url,
        ELESIM_HOST_USER="not a linux username",
        USER="not a linux username",
        LOGNAME="not a linux username",
        FAKE_BOOTSTRAP_SOURCE=str(bootstrap_source),
        DOCKER_LOG=str(docker_log),
    )

    completed = subprocess.run(
        ("bash", str(script)),
        cwd=tmp_path,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stdout
    assert archive_url not in (tmp_path / "docker.args").read_text(encoding="utf-8")
    docker_args = (tmp_path / "docker.args").read_text(encoding="utf-8").splitlines()
    assert "USER=dev" in docker_args
    assert "LOGNAME=dev" in docker_args
    assert "USERNAME=dev" in docker_args
    assert "ELESIM_HOST_USER=dev" in docker_args
    assert docker_args[0] == "--config"
    assert (tmp_path / "docker.config").read_text(encoding="utf-8") == "{}\n"
    assert not tuple((home / ".cache/elesim/setup").glob(".docker-config.*"))
    assert (tmp_path / "docker.env").read_text(encoding="utf-8") == (
        f"ELESIM_ARCHIVE_URL={archive_url}\n"
    )


def test_container_bootstrap_preserves_host_python_and_uses_compose_v2() -> None:
    script = (Path(__file__).resolve().parents[3] / "installer/install.sh").read_text(
        encoding="utf-8"
    )
    assert "python:3.10-slim" in script
    assert 'elesim_query_docker compose version' in script
    assert '"${docker_probe[@]}" "${docker_cmd[@]}" "$@"' in script
    assert "docker-credential-desktop.exe" in script
    assert 'bootstrap_docker_cmd+=(--config "$bootstrap_docker_config_dir")' in script
    assert '"${bootstrap_docker_cmd[@]}" "${docker_args[@]}" python:3.10-slim' in script
    assert "pip install" not in script
    assert 'docker_args+=(--publish "127.0.0.1:${gui_port}:${gui_port}")' in script
    assert '--workdir "$invocation_dir"' in script
    assert '"ELESIM_HOST_ARCH=$host_arch"' in script
    assert '"ELESIM_HOST_WSLG=$host_wslg"' in script
    assert 'host_user="${ELESIM_HOST_USER:-${USER:-${LOGNAME:-dev}}}"' in script
    assert 'if [[ ! "$host_user" =~ ^[a-z_][a-z0-9_-]{0,31}$ ]]; then' in script
    assert '--env "USER=$host_user"' in script
    assert '--env "LOGNAME=$host_user"' in script
    assert '--env "USERNAME=$host_user"' in script
    assert '"USER=$host_user"' in script
    assert '"LOGNAME=$host_user"' in script
    assert '"USERNAME=$host_user"' in script
    assert '"ELESIM_HOST_USER=$host_user"' in script
    assert '"ELESIM_VERIFY_BOOTSTRAP_SOURCE=1"' in script
    assert "port_is_in_use" in script
    assert "selected another available port" in script
    assert "gui_arguments=(gui)" in script
    assert "wizard|install|update|status)" in script
    assert 'if [[ "$argument" != "gui" ]]' in script
    assert 'bootstrap_tmp="$(mktemp "$cache_dir/.bootstrap.py.XXXXXX")"' in script
    assert 'curl -fsSL "$raw_url" -o "$bootstrap_tmp"' in script
    assert 'cp -- "$bootstrap_tmp" "$bootstrap_publish_tmp"' in script
    assert 'mv -f -- "$bootstrap_publish_tmp" "$bootstrap_file"' in script
    assert '--volume "$bootstrap_tmp:/tmp/elesim-bootstrap.py:ro"' in script
    assert '"$host_python" "$bootstrap_tmp"' in script
    assert 'docker_args+=(--env-file "$archive_env_file")' in script
    assert 'python /tmp/elesim-bootstrap.py "$@"' in script
    assert 'source_revision_file="$invocation_dir/maintenance/.bootstrap-source-revision"' in script
    assert 'ELESIM_SOURCE_REVISION_FILE=$source_revision_file' in script
    assert '"PYTHONNOUSERSITE=1"' in script


def test_docker_bootstrap_without_controlling_terminal_does_not_request_tty():
    script = (Path(__file__).resolve().parents[3] / "installer/install.sh").read_text()
    terminal_function = script.split("has_terminal() {", 1)[1].split("\n}", 1)[0]
    branch = script.split('  docker_args+=(--volume "$gui_release_handoff:$gui_release_handoff")', 1)[1]
    branch = "if ((gui_mode)); then\n :\n" + branch.split('\ncase "$invocation_dir/"', 1)[0]
    result = subprocess.run(
        ["bash", "-c", "set -euo pipefail\ngui_mode=0\ndocker_args=()\n"
         "has_terminal() {" + terminal_function + "\n}\n" + branch
         + '\nprintf "%s\\n" "${docker_args[@]}"'],
        start_new_session=True, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "--tty" not in result.stdout


@pytest.mark.parametrize("release_status", [0, 7])
def test_post_install_handoff_without_controlling_terminal(tmp_path, release_status):
    script = (Path(__file__).resolve().parents[3] / "installer/install.sh").read_text()
    # Run the actual post-install branch without downloading or running Docker.
    terminal_function = script.split("has_terminal() {", 1)[1].split("\n}", 1)[0]
    branch = script.split('  if [[ -s "$gui_release_handoff" ]]; then', 1)[1]
    branch = 'if [[ -s "$gui_release_handoff" ]]; then' + branch.split(
        "\nelif has_terminal; then", 1
    )[0]
    events = tmp_path / "events"
    for name, body in (
        ("elesim-release", f'printf "release\\n" >> "$EVENTS"\nexit {release_status}\n'),
        ("elesim-dev", 'printf "dev:%s\\n" "$*" >> "$EVENTS"\n'),
    ):
        wrapper = tmp_path / name
        wrapper.write_text("#!/bin/bash\n" + body)
        wrapper.chmod(0o755)
    handoff = tmp_path / "handoff"
    handoff.write_text(f"{tmp_path}/elesim-release\n{tmp_path}/elesim-dev\n")
    result = subprocess.run(
        ["bash", "-c", "set -euo pipefail\n"
         "fail() { exit 2; }\nhas_terminal() {" + terminal_function + "\n}\n" + branch],
        env={**os.environ, "gui_release_handoff": str(handoff), "EVENTS": str(events)},
        start_new_session=True, capture_output=True, text=True,
    )
    assert result.returncode == release_status, result.stderr
    assert events.read_text().splitlines() == (
        ["release", "dev:true"] if release_status == 0 else ["release"]
    )


@pytest.mark.parametrize("build_fails", [False, True])
def test_bootstrap_package_builds_preserve_validated_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, build_fails: bool,
) -> None:
    payload = _archive_payload(tmp_path)
    monkeypatch.setattr(
        urllib.request, "urlopen", _URLSequence(_Response(payload)),
    )
    url = "https://archives.example/elesim.tar.gz"
    root = download_source(url, tmp_path)
    revision = bootstrap_module._validated_source_revision(tmp_path, url, root)
    before = {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    build_paths: list[Path] = []

    def fake_run(command, **kwargs):
        if "venv" in command:
            python = Path(command[-1]) / "bin/python"
            python.parent.mkdir(parents=True)
            python.touch()
        if "--no-build-isolation" in command:
            project = Path(command[-1])
            build_paths.append(project)
            assert (project / "pyproject.toml").is_file()
            (project / "build").mkdir()
            (project / "build/generated.py").write_text("# build artifact\n")
            (project / "package.egg-info").mkdir()
            if build_fails:
                raise subprocess.CalledProcessError(1, command)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(bootstrap_module.subprocess, "run", fake_run)
    monkeypatch.setattr(bootstrap_module, "_ensure_bootstrap_pip", lambda _python: None)
    if build_fails:
        with pytest.raises(subprocess.CalledProcessError):
            bootstrap_module.prepare_bootstrap_venv(root, tmp_path)
    else:
        bootstrap_module.prepare_bootstrap_venv(root, tmp_path)
    assert len(build_paths) == (1 if build_fails else 2)
    assert all(not path.exists() for path in build_paths)
    assert before == {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    assert bootstrap_module._validated_source_revision(tmp_path, url, root) == revision


def test_bootstrap_environment_cache_reuses_dependencies_across_source_changes(tmp_path, monkeypatch):
    source = tmp_path / "source"
    for _, relative in bootstrap_module._SETUP_PROJECTS:
        project = source / relative
        project.mkdir(parents=True)
        (project / "pyproject.toml").write_text("project")
    lock = source / "payload/runtime/docker/setup/app/requirements.lock"
    lock.write_text("numpy==1.26.4")
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        if "venv" in command:
            python = Path(command[-1]) / "bin/python"
            python.parent.mkdir(parents=True)
            python.touch()
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(bootstrap_module.subprocess, "run", run)
    monkeypatch.setattr(bootstrap_module, "_ensure_bootstrap_pip", lambda _: None)
    cache = tmp_path / "cache"
    first = bootstrap_module.prepare_bootstrap_venv(source, cache)
    pins = {"setuptools>=68,<80", "packaging>=24.2,<26"}
    assert any("install" in call and pins.issubset(call) for call in calls), calls
    count = len(calls)
    assert bootstrap_module.prepare_bootstrap_venv(source, cache) == first
    assert len(calls) == count
    moved = tmp_path / "other-revision"
    shutil.copytree(source, moved)
    assert bootstrap_module.prepare_bootstrap_venv(moved, cache) == first
    assert len(calls) == count
    (moved / bootstrap_module._SETUP_PROJECTS[0][1] / "new.py").write_text("new code")
    second = bootstrap_module.prepare_bootstrap_venv(moved, cache)
    assert second != first
    assert not any("--upgrade" in call or "-r" in call for call in calls[count:])
    count = len(calls)
    (moved / "payload/runtime/docker/setup/app/requirements.lock").write_text("numpy==2.0.0")
    assert bootstrap_module.prepare_bootstrap_venv(moved, cache) != second
    assert any("-r" in call for call in calls[count:])


def test_bootstrap_failed_environment_is_not_published(tmp_path):
    with pytest.raises(RuntimeError, match="interrupted"):
        with bootstrap_module._prepared_environment(tmp_path, "test") as (failed, reused):
            assert not reused
            raise RuntimeError("interrupted")
    assert not (tmp_path / "test/ready").exists()
    with bootstrap_module._prepared_environment(tmp_path, "test") as (retry, reused):
        assert not reused
        assert retry != failed
        (retry / "bin").mkdir()
        (retry / "bin/python").touch()
    with bootstrap_module._prepared_environment(tmp_path, "test") as (cached, reused):
        assert reused and cached == retry


def test_bootstrap_application_reads_shared_dependencies_in_real_venv(tmp_path, monkeypatch):
    source = tmp_path / "source"
    for _, relative in bootstrap_module._SETUP_PROJECTS:
        (source / relative).mkdir(parents=True)
    (source / "payload/runtime/docker/setup/app/requirements.lock").write_text("fixture")

    def install_dependencies(source, cache, environment):
        subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(environment)], check=True)
        site = bootstrap_module._venv_site(environment)
        (site / "cached_library.py").write_text("VALUE = 'shared'\n")

    def install_packages(source, cache, environment):
        result = subprocess.run([str(environment / "bin/python"), "-I", "-c",
                                 "import cached_library, sys; print(cached_library.VALUE); print(sys.prefix)"],
                                check=True, capture_output=True, text=True)
        assert result.stdout.splitlines() == ["shared", str(environment)]

    monkeypatch.setattr(bootstrap_module, "_install_bootstrap_dependencies", install_dependencies)
    monkeypatch.setattr(bootstrap_module, "_install_bootstrap_packages", install_packages)
    monkeypatch.setattr(bootstrap_module, "_progress_command", lambda source, cache, title, command: command)
    bootstrap_module.prepare_bootstrap_venv(source, tmp_path / "cache")


def test_bootstrap_concurrent_environment_preparation_publishes_once(tmp_path):
    barrier = threading.Barrier(2)

    def prepare():
        barrier.wait(timeout=5)
        with bootstrap_module._prepared_environment(tmp_path, "shared") as (environment, reused):
            if not reused:
                (environment / "bin").mkdir()
                (environment / "bin/python").touch()
            return environment, reused

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(prepare) for _ in range(2)]
        results = [future.result(timeout=10) for future in futures]
    assert results[0][0] == results[1][0]
    assert sorted(reused for _, reused in results) == [False, True]


def test_bootstrap_progress_command_runs_standalone_helper(tmp_path, monkeypatch):
    monkeypatch.delenv("ELESIM_BUILD_PROGRESS", raising=False)
    monkeypatch.delenv("ELESIM_VERBOSE", raising=False)
    source = Path(bootstrap_module.__file__).resolve().parents[1]
    command = bootstrap_module._progress_command(
        source, tmp_path, "Prepare setup dependencies",
        (sys.executable, "-c", "[print('pip output', i) for i in range(300)]"),
    )
    result = subprocess.run(command, capture_output=True, timeout=10)
    assert result.returncode == 0, result.stderr
    assert result.stdout == b""
    assert b"Prepare setup dependencies" in result.stderr
    assert "  │ ...\n".encode() in result.stderr
    log, = (tmp_path / "logs/setup").glob("*.log")
    assert len(log.read_text().splitlines()) == 300


@pytest.mark.parametrize("args,expected", [
    (["--state", "install", "gui"], "gui"),
    (["--state=gui", "update"], "update"),
    (["wizard"], "wizard"),
    ([], "gui"),
])
def test_setup_command_does_not_mistake_state_path_for_subcommand(args, expected):
    assert bootstrap_module._setup_command(args) == expected


def test_jetson_bootstrap_uses_host_ros_without_exposing_gui() -> None:
    script = (Path(__file__).resolve().parents[3] / "installer/install.sh").read_text(
        encoding="utf-8"
    )

    assert "host_bootstrap=0" in script
    assert "[[ -r /opt/ros/humble/setup.bash ]]" in script
    assert 'command -v colcon >/dev/null 2>&1' in script
    assert '"$host_python" -m venv --help' in script
    assert 'env "${host_bootstrap_env[@]}" "$host_python" "$bootstrap_tmp"' in script
    assert "--host 127.0.0.1" in script


def test_scoped_updates_retire_only_the_previous_private_download(tmp_path, monkeypatch):
    from elesim_setup import source_retention

    state = tmp_path / "install-state.json"
    cache = tmp_path / "cache"
    url = "https://codeload.github.com/owner/elesim/tar.gz/main"
    commits = ("1" * 40, "2" * 40)
    opener = _URLSequence(*(_Response(_archive_payload(tmp_path, commit=c)) for c in commits))
    monkeypatch.setattr(urllib.request, "urlopen", opener)
    monkeypatch.setattr(bootstrap_module, "prepare_bootstrap_venv", lambda *_: Path("/fake/setup"))
    monkeypatch.setattr(bootstrap_module, "preflight_setup", lambda _: None)
    monkeypatch.setattr(bootstrap_module, "_progress_command", lambda _s, _c, _t, cmd, **kw: cmd)
    monkeypatch.delenv("ELESIM_VERIFY_BOOTSTRAP_SOURCE", raising=False)
    monkeypatch.delenv("ELESIM_SOURCE_REVISION_FILE", raising=False)

    def generate(command, **kwargs):
        source = command[command.index("--source-root") + 1]
        state.write_text(json.dumps({"source_root": source, "container_network": {
            "docker_context": "default", "docker_engine_id": "abc"}}))
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", generate)
    monkeypatch.setattr(source_retention, "container_mounts", lambda *_: [])
    monkeypatch.setattr(source_retention, "host_references", lambda _: set())
    args = ["--cache", str(cache), "--url", url, "--state", str(state), "update"]
    assert bootstrap_module.main(args) == 0
    first = Path(json.loads(state.read_text())["source_root"])
    assert bootstrap_module.main(args) == 0
    second = Path(json.loads(state.read_text())["source_root"])
    assert second != first and first.exists() and second.exists()
    assert source_retention.collect(state) == [first.parent]
    assert second.exists() and not first.exists()


def test_short_archive_without_read_exception_retries_before_extract(tmp_path, monkeypatch):
    partial = _Response(b'partial')
    partial.length = 128
    opener = _URLSequence(partial, _Response(_archive_payload(tmp_path)))
    monkeypatch.setattr(urllib.request, 'urlopen', opener)
    delays = []
    monkeypatch.setattr(bootstrap_module.time, 'sleep', delays.append)
    root = download_source('https://archives.example/source', tmp_path)
    assert root.is_dir() and delays == [2] and partial.closed


def test_source_failure_leaves_private_diagnostic_outside_temporary_archive(tmp_path, monkeypatch):
    url = 'https://archives.example/source?token=private'
    opener = _URLSequence(urllib.error.HTTPError(url, 403, 'Forbidden', {}, io.BytesIO()))
    monkeypatch.setattr(urllib.request, 'urlopen', opener)
    with pytest.raises(BootstrapError, match='source-download') as error:
        download_source(url, tmp_path)
    assert len(opener.requests) == 1
    log, = tmp_path.rglob('source-download-*.log')
    assert str(log) in str(error.value) and log.stat().st_mode & 0o777 == 0o600
    detail = log.read_text()
    assert 'role=setup' in detail and 'attempt=1/4' in detail and 'HTTP 403' in detail
    assert 'private' not in detail and 'token=' not in detail


@pytest.mark.parametrize(("wsl", "mounted", "expected"), [(0, True, "0"), (1, False, "0"), (1, True, "1")])
def test_wslg_mount_requires_wsl(tmp_path, wsl, mounted, expected):
    script = (Path(__file__).resolve().parents[3] / "installer/install.sh").read_text()
    probe = script[script.index("host_wslg=0"):script.index("host_display=0")]
    mount = tmp_path / "wslg"
    if mounted:
        mount.mkdir()
    command = probe.replace("/mnt/wslg", '"$1"') + 'echo "$host_wslg"'
    result = subprocess.check_output(
        ["bash", "-ec", command, "_", str(mount)], env={**os.environ, "host_wsl": str(wsl)}, text=True,
    )
    assert result.strip() == expected
