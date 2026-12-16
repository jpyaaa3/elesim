from __future__ import annotations

import subprocess
import re
from pathlib import Path

import pytest

from workbench.tools.release.build import (
    copy_interfaces,
    bind_release_data_paths,
    copy_robot_runtime,
    copy_role_data,
    copy_role_config,
    copy_sim_bundle,
)
from workbench.tools.release.verify import ReleaseVerificationError


ROOT = Path(__file__).resolve().parents[4]


@pytest.mark.parametrize('filename', ['reconstruction.example.yaml', 'scan.example.yaml', 'scan.integrated.yaml'])
def test_reconstruction_example_uses_release_data_without_changing_hashes(tmp_path, filename):
    import yaml
    copy_role_config(ROOT / "payload/config/pilot", tmp_path, "pilot")
    path = tmp_path / 'config' / filename
    original = yaml.safe_load(path.read_text())
    bind_release_data_paths(tmp_path, "pilot")
    result = yaml.safe_load(path.read_text())
    for name in ("arm", "hand_eye"):
        before = original["models"]["pose"]["assets"][name]
        after = result["models"]["pose"]["assets"][name]
        assert Path(after["path"]) == Path("../data") / Path(before["path"]).relative_to("../../data")
        assert after["sha256"] == before["sha256"]
    assert result["models"]["segmenter"] == original["models"]["segmenter"]
    assert result["models"]["mesher"] == original["models"]["mesher"]


@pytest.mark.parametrize(
    ("role", "template"),
    (
        ("pilot", "runtime.public.example.yaml"),
        ("sim", "runtime.public.example.yaml"),
        ("ui", "public.example.yaml"),
        ("robot", "public.example.yaml"),
    ),
)
def test_release_config_excludes_only_public_template(
    tmp_path: Path,
    role: str,
    template: str,
) -> None:
    project = tmp_path / role
    config = project / "config"
    perception = config / "perception"
    perception.mkdir(parents=True)
    config_name = "config.yaml" if role in ("pilot", "sim") else "default.yaml"
    (config / config_name).write_text("runtime: true\n", encoding="utf-8")
    (config / template).write_text("public: true\n", encoding="utf-8")
    yolo = perception / "detector.yolo.example.json"
    yolo.write_text("{}\n", encoding="utf-8")
    if role == "pilot":
        models = config / "imu_models"
        models.mkdir()
        (models / "identity.json").write_text("{}\n", encoding="utf-8")
    release = tmp_path / "release"
    stale_template = release / "config" / template
    stale_template.parent.mkdir(parents=True)
    stale_template.write_text("stale: true\n", encoding="utf-8")

    copy_role_config(project, release, role)

    assert (release / "config" / config_name).is_file()
    assert not (release / "config" / template).exists()
    assert (release / "config/perception/detector.yolo.example.json").is_file()
    if role == "pilot":
        assert (release / "config/imu_models/identity.json").is_file()


def test_sim_release_keeps_the_validated_mock_object_catalog(tmp_path: Path) -> None:
    release = tmp_path / "release"

    copy_role_data("sim", release)
    for name in ("arm.urdf", "robot.yml", "metadata.json"):
        assert (release / "data/models/planning/zed-mini" / name).is_file()

    assert (release / "data/models/objects/demo_box.obj").read_bytes() == (
        ROOT / "payload/data/models/objects/demo_box.obj"
    ).read_bytes()


def test_sim_release_contains_only_the_immutable_bundle(tmp_path):
    source = tmp_path / "model"
    for name in ("zed-mini", "d435", "extras"):
        (source / name).mkdir(parents=True)
        (source / name / "bundle.json").write_text(name)
    extra = source / "extras/assets/must-not-ship.obj"
    extra.parent.mkdir()
    extra.write_text("extra")
    release = tmp_path / "release"
    copy_sim_bundle(source, release)
    assert {str(p.relative_to(release)): p.read_text() for p in release.rglob("*") if p.is_file()} == {
        "data/models/assemblies/zed-mini/bundle.json": "zed-mini",
        "data/models/assemblies/d435/bundle.json": "d435",
    }
    assert not (release / "model/extras").exists()


ROSIDL = ("msg/RgbdFrame.msg", "srv/Extra.srv", "action/Extra.action")


@pytest.fixture
def interfaces(tmp_path):
    source = tmp_path / "elesim_interfaces"
    for relative in ("package.xml", *ROSIDL):
        path = source / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(relative)
    (source / "CMakeLists.txt").write_text(
        "rosidl_generate_interfaces(${PROJECT_NAME}\n"
        + "".join(f'  "{name}"\n' for name in ROSIDL) + ")\n"
    )
    return source


def test_release_copies_ros_interface_source_without_colcon_artifacts(tmp_path, interfaces):
    (interfaces / "build").mkdir()
    (interfaces / "build/generated").write_text("no")
    release = tmp_path / "release"
    copy_interfaces(interfaces, release)
    copied = release / "interfaces/elesim_interfaces"
    for relative in ("package.xml", "CMakeLists.txt", *ROSIDL):
        assert (copied / relative).read_bytes() == (interfaces / relative).read_bytes(), relative
    assert not (copied / "build").exists()


@pytest.mark.parametrize("missing", ROSIDL)
def test_release_refuses_missing_cmake_declared_rosidl_source(tmp_path, interfaces, missing):
    (interfaces / missing).unlink()
    with pytest.raises(ReleaseVerificationError, match=re.escape(missing)):
        copy_interfaces(interfaces, tmp_path / "release")


def test_robot_release_copies_exactly_both_service_units(tmp_path: Path) -> None:
    project = tmp_path / "robot"
    (project / "systemd").mkdir(parents=True)
    (project / "native_arm/vendor").mkdir(parents=True)
    (project / "native_arm/build.py").write_text("builder", encoding="utf-8")
    (project / "native_arm/vendor/LICENSE").write_text("license", encoding="utf-8")
    firmware = project / "firmware/teensy_dual_bno080"
    firmware.mkdir(parents=True)
    (project / "firmware/README.md").write_text("manual upload", encoding="utf-8")
    (firmware / "teensy_dual_bno080.ino").write_text("void setup() {}", encoding="utf-8")
    (project / "install.sh").write_text("#!/bin/bash\n", encoding="utf-8")
    for name in ("elesim-robot.service", "elesim-unitree-bridge.service"):
        (project / "systemd" / name).write_text(name, encoding="utf-8")
    (project / "systemd/unrelated.service").write_text("no", encoding="utf-8")
    release = tmp_path / "release"
    release.mkdir()

    copy_robot_runtime(project, release)

    assert {path.name for path in (release / "systemd").iterdir()} == {
        "elesim-robot.service",
        "elesim-unitree-bridge.service",
    }
    assert (release / "firmware/teensy_dual_bno080/teensy_dual_bno080.ino").is_file()


def test_robot_release_refuses_an_incomplete_service_set(tmp_path: Path) -> None:
    project = tmp_path / "robot"
    (project / "systemd").mkdir(parents=True)
    (project / "install.sh").write_text("#!/bin/bash\n", encoding="utf-8")
    (project / "systemd/elesim-robot.service").write_text("unit", encoding="utf-8")

    with pytest.raises(FileNotFoundError, match="elesim-unitree-bridge.service"):
        copy_robot_runtime(project, tmp_path / "release")


def test_robot_install_script_only_reports_privileged_follow_up() -> None:
    script = ROOT / "payload/runtime/native/robot/install.sh"
    text = script.read_text(encoding="utf-8")

    completed = subprocess.run(
        ("bash", "-n", str(script)),
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    assert "elesim-unitree-bridge.service" in text
    assert "elesim-robot.service" in text
    assert "venv/bin/elesim-unitree-bridge" in text
    assert "No account, group, /etc configuration, or systemd state was changed." in text
    assert "sudo " not in text
    assert "systemctl " not in text
    assert "useradd " not in text
    assert "groupadd " not in text


def test_pilot_release_includes_portable_planning_artifact(tmp_path: Path) -> None:
    import json
    import xml.etree.ElementTree as ET
    release = tmp_path / "pilot"
    copy_role_data("pilot", release)
    model = release / "data/models/planning/zed-mini"
    metadata = json.loads((model / "metadata.json").read_text())
    assert len(metadata["joint_names"]) == 4
    assert (model / "robot.yml").is_file()
    assert not ET.parse(model / "arm.urdf").findall(".//mesh")
