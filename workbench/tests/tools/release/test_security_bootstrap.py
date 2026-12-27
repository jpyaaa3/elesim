from __future__ import annotations

import os
import subprocess
import sys
import zipfile
from pathlib import Path

from workbench.tools.release.build import build_wheel, copy_infrastructure
from workbench.tools.release.verify import verify_infrastructure_layout


def test_release_infrastructure_contains_dds_aware_installers(tmp_path: Path) -> None:
    source = Path(__file__).resolve().parents[4]
    release_root = tmp_path / "releases"
    stale_package = release_root / "infra/setup/package"
    stale_package.mkdir(parents=True)
    (stale_package / "requirements-media.lock").write_text("stale\n", encoding="utf-8")
    (stale_package / "tests").mkdir()

    copy_infrastructure(source, release_root)

    assert not (release_root / "infra/bootstrap_security.py").exists()
    assert not (release_root / "infra/coturn").exists()
    assert (release_root / "infra/setup/bootstrap.py").is_file()
    assert (release_root / "infra/setup/install.sh").is_file()
    assert (release_root / "infra/setup/bootstrap-contract.json").is_file()
    assert (release_root / "infra/containers/Dockerfile.app").is_file()
    assert (release_root / "infra/development/Dockerfile").is_file()
    assert (release_root / "infra/setup/package/pyproject.toml").is_file()
    assert (
        release_root
        / "infra/setup/package/elesim_setup/setup_web/fonts/NotoSansCJKkr-Regular.otf"
    ).is_file()
    package = release_root / "infra/setup/package"
    assert {path.name for path in package.iterdir()} == {
        "pyproject.toml",
        "requirements.lock",
        "elesim_setup",
        "elesim_connections",
    }
    assert not (package / "tests").exists()
    assert not (package / "requirements-media.lock").exists()
    assert not tuple(package.rglob("*.egg-info"))
    assert not tuple(package.rglob("__pycache__"))


def test_release_setup_package_contains_instance_and_publication_modules(
    tmp_path: Path,
) -> None:
    """The curl/release setup context must ship the complete setup module set."""
    source = Path(__file__).resolve().parents[4]
    release_root = tmp_path / "releases"
    copy_infrastructure(source, release_root)

    package = release_root / "infra/setup/package/elesim_setup"
    expected = {
        "instance_compose.py",
        "instance_identity.py",
        "instance_listing.py",
        "instance_preparation.py",
        "instance_publication.py",
        "instance_remove.py",
        "instance_runtime.py",
        "instance_security.py",
        "instance_update.py",
        "instances.py",
        "operation_lock.py",
        "manager_ownership.py",
        "native_activation.py",
        "native_instances.py",
        "native_releases.py",
        "native_update.py",
        "native_access.py",
        "native_lifecycle.py",
        "native_migration.py",
        "management_refresh.py",
        "demo_profile.py",
        "source_target.py",
        "releases.py",
        "release_publication.py",
    }
    assert {path.name for path in package.glob("*.py")} >= expected
    assert (package.parent / "elesim_connections/instance_update.py").is_file()
    assert (package.parent / "elesim_connections/instance_workspace.py").is_file()
    verify_infrastructure_layout(release_root)


def test_setup_wheel_contains_browser_assets_and_cjk_font(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[4]
    release_root = tmp_path / "releases"
    copy_infrastructure(root, release_root)
    project = release_root / "infra/setup/package"
    wheel_dir = tmp_path / "wheels"
    wheel_dir.mkdir()

    previous_artifacts = (project / "build/sentinel", project / "local.egg-info/sentinel")
    for path in previous_artifacts:
        path.parent.mkdir()
        path.write_text("existing output")
    wheel = build_wheel(project, wheel_dir)
    assert build_wheel(project, wheel_dir) == wheel
    assert all(path.read_text() == "existing output" for path in previous_artifacts)

    with zipfile.ZipFile(wheel) as archive:
        members = set(archive.namelist())
        entry_points = archive.read(
            next(name for name in members if name.endswith(".dist-info/entry_points.txt"))
        ).decode("utf-8")
    required = {
        "elesim_setup/setup_web/index.html",
        "elesim_setup/setup_web/app.js",
        "elesim_setup/setup_web/i18n.json",
        "elesim_setup/setup_web/icon.svg",
        "elesim_setup/setup_web/fonts/NotoSansCJKkr-Regular.otf",
        "elesim_connections/connection_manager_web/index.html",
        "elesim_connections/connection_manager_web/app.js",
        "elesim_connections/connection_manager_web/i18n.json",
        "elesim_connections/connection_manager_web/icon.svg",
        "elesim_connections/connection_manager_web/pencil.svg",
        "elesim_connections/connection_manager_web/private-key-warning.svg",
        "elesim_setup/ownership.py",
        "elesim_setup/instance_listing.py",
        "elesim_setup/instance_publication.py",
        "elesim_setup/instance_update.py",
        "elesim_setup/source_target.py",
        "elesim_setup/native_activation.py",
        "elesim_setup/native_instances.py",
        "elesim_setup/native_releases.py",
        "elesim_setup/native_update.py",
        "elesim_setup/native_access.py",
        "elesim_setup/native_lifecycle.py",
        "elesim_setup/native_migration.py",
        "elesim_setup/management_refresh.py",
        "elesim_setup/demo_profile.py",
        "elesim_connections/instance_update.py",
        "elesim_connections/instance_workspace.py",
        "elesim_setup/uninstall.py",
        "elesim_setup/shell.py",
    }
    assert not required - members, sorted(required - members)
    assert "elesim-setup = elesim_setup.cli:main" in entry_points
    assert "elesim-connections = elesim_connections.connections:main" in entry_points
    assert "elesim-uninstall = elesim_setup.uninstall:main" in entry_points

    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join(
        (str(wheel), str(root / "payload/runtime/common/protocol"))
    )
    completed = subprocess.run(
        (sys.executable, "-m", "elesim_setup.cli", "gui", "--help"),
        cwd=tmp_path,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=30,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout
    assert "gui" in completed.stdout
