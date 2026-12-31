"""Regressions for the October Jetson installation failures; no devices needed."""
from dataclasses import replace
import json
import os
from pathlib import Path
import struct
import subprocess
import sys

import pytest
import yaml

from elesim_setup import configuration, installer, network
from elesim_setup.capabilities import require_free_space
from elesim_setup.state import ComputeSettings, DdsSettings, InstallState, RobotHostSettings
from elesim_setup.container_installer import ContainerInstaller
from conftest import copy_role_configs
from installer import bootstrap


@pytest.mark.parametrize("common,roll", [(2500, 4400), (2100, 4400), (2500, 3100), (2500, None)])
def test_refresh_migrates_only_previous_jetson_current_profile_once(local_state, common, roll):
    state = local_state(roles=("robot",), dds=DdsSettings(interface="tailscale0"))
    host = RobotHostSettings("operator", "elesim-unitree", Path("/srv/unitree"), "eno1", 0)
    source = state.source_path / "payload/config/robot"
    path = configuration.generated_config_path(state, "robot")
    template = path.with_name("default.yaml")
    copy_role_configs(state)
    old = yaml.safe_load(template.read_text())
    old["arm"]["current_limit_ma"] = 2500
    del old["arm"]["motor_gains"]
    template.write_text(yaml.safe_dump(old))
    configuration.generate_role_configs(state, robot_host=host)
    existing = yaml.safe_load(path.read_text())
    arm = existing["arm"]
    arm.update(current_limit_ma=common, baudrate=57600)
    if roll is not None:
        arm["roll_current_limit_ma"] = roll
    path.write_text(yaml.safe_dump(existing))

    def refresh():
        previous = configuration.robot_default_current_ma(template)
        configuration.copy_app_config_tree(source, path.parent, "robot")
        configuration.generate_role_configs(state, robot_host=host, previous_robot_current_ma=previous)
        return yaml.safe_load(path.read_text())

    updated = refresh()
    expected = dict(arm, motor_gains=yaml.safe_load(template.read_text())["arm"]["motor_gains"])
    if (common, roll) == (2500, 4400):
        expected["current_limit_ma"] = 4400
        del expected["roll_current_limit_ma"]
    assert updated["arm"] == expected
    assert refresh() == updated
    # A deliberate later edit to exactly the old values must survive reconfiguration.
    updated["arm"].update(current_limit_ma=2500, roll_current_limit_ma=4400)
    path.write_text(yaml.safe_dump(updated))
    configuration.generate_role_configs(state, robot_host=host)
    assert yaml.safe_load(path.read_text()) == updated
    assert refresh() == updated


def test_failed_native_build_keeps_previous_current_template_for_retry(local_state, monkeypatch):
    state = local_state(roles=("robot",), dds=DdsSettings(interface="tailscale0"))
    template = configuration.generated_config_path(state, "robot").with_name("default.yaml")
    template.parent.mkdir(parents=True)
    template.write_text("arm: {current_limit_ma: 2500}\n")
    update = installer.Installer(state, dry_run=True)
    monkeypatch.setattr(update, "_ensure_venv", lambda path, **kw: path / "bin/python")
    monkeypatch.setattr(update, "_pip", lambda *args: None)
    monkeypatch.setattr(update, "_install_project", lambda *args: None)

    def fail_build(command):
        assert command[1].endswith("native_arm/build.py")
        raise RuntimeError("build failed")

    monkeypatch.setattr(update, "_run", fail_build)
    with pytest.raises(RuntimeError, match="build failed"):
        update._install_role("robot")
    assert configuration.robot_default_current_ma(template) == 2500


def test_native_refresh_keeps_field_limits_and_only_fills_missing_speeds(local_state, tmp_path, monkeypatch):
    state = local_state(roles=("robot",), dds=DdsSettings(interface="tailscale0"))
    host = RobotHostSettings("operator", "elesim-unitree", Path("/srv/unitree"), "eno1", 0)
    source = state.source_path / "payload/config/robot"
    path = configuration.generated_config_path(state, "robot")

    def refresh():
        configuration.copy_app_config_tree(source, path.parent, "robot")
        configuration.generate_role_configs(state, robot_host=host)
        return yaml.safe_load(path.read_text())

    fresh = refresh()
    assert configuration.robot_arm_review(path) == ()
    arm = fresh["arm"]
    assert arm["baudrate"] == 1_000_000
    velocities = ("profile_vel_linear", "profile_vel_roll", "profile_vel_seg1", "profile_vel_seg2")
    assert [arm[key] for key in velocities] == [218, 218, 122, 218]
    accelerations = ("profile_acc_linear", "profile_acc_roll", "profile_acc_seg1", "profile_acc_seg2")
    assert [arm[key] for key in accelerations] == [10, 10, 6, 6]
    assert arm["current_limit_ma"] == 4400 and arm.get("roll_current_limit_ma") is None
    assert fresh["mapping"]["linear_q_min_m"] == -0.13

    # The field installation inherited the first two velocities from its old
    # Python package. Only the Bend velocities were explicit in installed.yaml.
    del arm["profile_vel_linear"], arm["profile_vel_roll"]
    # A previously installed 57,600 bps bus must survive the 1 Mbps default.
    arm.update(baudrate=57_600, roll_current_limit_ma=3100, profile_vel_seg1=60,
               profile_vel_seg2=60, linear_u_max_deg=259.0, linear_u_limit_deg=199.0,
               max_bend_rad_s=1.0)
    fresh["mapping"].update(linear_u_max=259.0, linear_u_limit=199.0, linear_q_min_m=-0.23)
    path.write_text(yaml.safe_dump(fresh))
    updated = refresh()
    assert [updated["arm"][key] for key in velocities] == [218, 218, 60, 60]
    assert updated["arm"] == {**arm, "profile_vel_linear": 218, "profile_vel_roll": 218}
    assert updated["mapping"] == fresh["mapping"]
    assert refresh() == updated
    review = configuration.robot_arm_review(path)
    details, _, groups, action = review
    assert "mapping.linear_q_min_m" in details and "arm.profile_vel_seg1" in details
    assert "arm.roll_current_limit_ma" in details and "3100" not in details
    assert "arm.profile_vel_linear" not in details
    assert groups == "Review mapping, limits, speed, current, baud"
    assert "installed.yaml" in action
    assert yaml.safe_load(path.read_text()) == updated

    monkeypatch.setenv("ELESIM_BUILD_PROGRESS", "compact")
    monkeypatch.setenv("COLUMNS", "80")
    command = bootstrap._progress_command(
        state.source_path, tmp_path, "Generate installation artifacts",
        (sys.executable, "-c", "import sys; print(sys.stdin.read())"),
        hide_setup_output=True,
    )
    result = subprocess.run(command, input="previous output\n" + "\n".join(review),
                            capture_output=True, text=True, check=True, timeout=10)
    assert groups in result.stderr and action in result.stderr
    assert details not in result.stderr
    log, = (tmp_path / "logs/setup").glob("*.log")
    assert details in log.read_text()


def test_native_reconfigure_migrates_host_facts_and_preserves_motor_calibration(local_state):
    state = local_state(roles=("robot",), dds=DdsSettings(domain_id=1, interface="tailscale0"))
    copy_role_configs(state)
    host = RobotHostSettings("operator", "elesim-unitree", Path("/srv/unitree"), "eno1", 0)
    written = configuration.generate_role_configs(state, robot_host=host)["robot"]
    installed = yaml.safe_load(written.read_text())
    installed["arm"]["current_limit_ma"] = 2100
    installed["mapping"]["linear_u_limit"] = 240.0
    written.write_text(yaml.safe_dump(installed))
    state.save()
    network._apply_configuration_transaction(state.state_path, replace(state, dds=replace(state.dds, domain_id=2)))
    after = yaml.safe_load(written.read_text())
    persisted = InstallState.load(state.state_path)
    assert persisted.robot_host == host
    assert after["go2"]["network_interface"] == "eno1"
    assert after["go2"]["ros_workspace"] == "/srv/unitree"
    assert after["go2"]["ros_domain_id"] == 0
    assert after["dds"]["domain_id"] == 2
    assert after["arm"]["current_limit_ma"] == 2100
    assert after["mapping"]["linear_u_limit"] == 240.0


def test_robot_host_roundtrip_and_v11_read_migration(local_state):
    state = replace(local_state(roles=("robot",)), robot_host=RobotHostSettings(
        "operator", "bridge", Path("/srv/ros2"), "eno1", 1,
    ))
    assert InstallState.from_dict(json.loads(json.dumps(state.to_dict()))) == state
    legacy = state.to_dict()
    legacy["schema_version"] = 11
    legacy.pop("robot_host")
    assert InstallState.from_dict(legacy).robot_host is None


def test_fresh_domains_are_separate_without_rewriting_legacy_graph(local_state):
    assert DdsSettings().domain_id == 1
    assert RobotHostSettings("robot", "bridge", Path("/srv/unitree")).unitree_domain_id == 0
    raw = local_state(roles=("ui",)).to_dict()
    raw["schema_version"] = 11
    raw["dds"]["domain_id"] = 0
    assert InstallState.from_dict(raw).dds.domain_id == 0
    del raw["dds"]["domain_id"]
    assert InstallState.from_dict(raw).dds.domain_id == 0


def test_explicit_native_host_override_updates_only_selected_fields(local_state, monkeypatch):
    saved = RobotHostSettings("operator", "bridge", Path("/srv/old"), "eno1", 1)
    state = replace(local_state(roles=("robot",)), robot_host=saved)
    for key in ("ELESIM_UNITREE_ROS2_WS", "UNITREE_ROS2_WS", "ELESIM_UNITREE_INTERFACE", "ELESIM_UNITREE_DOMAIN_ID"):
        monkeypatch.delenv(key, raising=False)
    assert installer.Installer(state, dry_run=True).state.robot_host == saved
    monkeypatch.setenv("ELESIM_UNITREE_DOMAIN_ID", "0")
    updated = installer.Installer(state, dry_run=True).state.robot_host
    assert updated == replace(saved, unitree_domain_id=0)


@pytest.mark.parametrize("operation", ["rewrite", "failed-copy", "rollback"])
def test_atomic_config_rewrite_preserves_named_service_account_acl(tmp_path, monkeypatch, operation):
    path = tmp_path / "installed.yaml"
    path.write_text("old")
    # Linux access ACL: owner rw, named service UID read, group none, mask read.
    acl = struct.pack("<I", 2) + b"".join(
        struct.pack("<HHI", tag, permission, identity)
        for tag, permission, identity in (
            (1, 6, 0xFFFFFFFF), (2, 4, 65534), (4, 0, 0xFFFFFFFF),
            (16, 4, 0xFFFFFFFF), (32, 0, 0xFFFFFFFF),
        )
    )
    try:
        os.setxattr(path, "system.posix_acl_access", acl)
    except OSError as exc:
        if exc.errno in {95, 38}:
            pytest.skip("filesystem does not implement POSIX ACLs")
        raise
    expected = os.getxattr(path, "system.posix_acl_access")
    if operation == "failed-copy":
        monkeypatch.setattr(configuration.shutil, "copystat", lambda *args: None)
        with pytest.raises(OSError):
            configuration._atomic_text(path, "new")
    elif operation == "rollback":
        from elesim_setup.install_transaction import RefreshControlRollback
        manifest = tmp_path / "manifest.json"
        manifest.write_text("unchanged")
        with pytest.raises(RuntimeError, match="generation failed"):
            with RefreshControlRollback(manifest=manifest, paths=[path]):
                configuration._atomic_text(path, "new")
                os.removexattr(path, "system.posix_acl_access")
                raise RuntimeError("generation failed")
    else:
        configuration._atomic_text(path, "new")
    assert path.read_text() == ("new" if operation == "rewrite" else "old")
    assert os.getxattr(path, "system.posix_acl_access") == expected
    assert path.stat().st_mode & 0o777 == 0o640


def test_native_venv_uses_base_interpreter_instead_of_private_setup_cache(tmp_path, monkeypatch):
    value = object.__new__(installer.Installer)
    value.log = lambda _: None
    commands = []
    value._run = commands.append
    monkeypatch.setattr(installer.sys, "executable", "/private/setup/cache/python")
    monkeypatch.setattr(installer.sys, "_base_executable", "/usr/bin/python3")
    monkeypatch.setattr(installer, "_ensure_python_pip", lambda _: None)
    value._ensure_venv(tmp_path / "robot-venv", system_site_packages=True)
    assert commands == [(str(Path("/usr/bin/python3").resolve()), "-m", "venv",
                         "--system-site-packages", str(tmp_path / "robot-venv"))]


def test_space_check_fails_before_writing_destination(tmp_path, monkeypatch):
    monkeypatch.setattr("elesim_setup.capabilities.shutil.disk_usage", lambda _: type("Usage", (), {"free": 10})())
    destination = tmp_path / "not-created/install"
    with pytest.raises(OSError, match="Insufficient free space.*backup"):
        require_free_space(destination, required_bytes=100, purpose="backup")
    assert not destination.exists()


def test_ui_field_gpu_choice_migrates_and_explicit_instance_choice_wins(local_state, monkeypatch):
    monkeypatch.setattr("elesim_setup.container_installer.detect_install_wslg", lambda: False)
    state = local_state(roles=("ui",), compute=ComputeSettings("cpu"))
    policy = state.prefix_path / "maintenance/ui-rendering.json"
    policy.parent.mkdir(parents=True)
    policy.write_text('{"backend":"nvidia"}')
    state.save()
    migrated = InstallState.load(state.state_path)
    assert migrated.ui_compute == ComputeSettings("inherit")
    migrated.save()
    policy.unlink()
    assert InstallState.load(state.state_path).ui_compute == ComputeSettings("inherit")
    value = ContainerInstaller(migrated)
    value._image_fingerprints["elesim/ui:local"] = "a" * 64
    gpu = value._role_service("ui")
    assert gpu["user"] == f"{os.getuid()}:{os.getgid()}"
    assert gpu["environment"]["LIBGL_ALWAYS_SOFTWARE"] == "0"
    assert gpu["environment"]["__GLX_VENDOR_LIBRARY_NAME"] == "nvidia"
    cpu = value._role_service("ui", compute=ComputeSettings("cpu"))
    assert cpu["environment"]["LIBGL_ALWAYS_SOFTWARE"] == "1"
    assert "__GLX_VENDOR_LIBRARY_NAME" not in cpu["environment"]
    selected = value._role_service("ui", compute=ComputeSettings("specific", "GPU-render"))
    reservation = selected["deploy"]["resources"]["reservations"]["devices"][0]
    assert tuple(reservation["device_ids"]) == ("GPU-render",)
    assert "CUDA_VISIBLE_DEVICES" not in selected["environment"]


def test_ui_policy_rejects_dangling_symlink(local_state):
    state = local_state(roles=("ui",))
    policy = state.prefix_path / "maintenance/ui-rendering.json"
    policy.parent.mkdir(parents=True)
    policy.symlink_to(policy.parent / "missing.json")
    with pytest.raises(ValueError, match="non-symlinked"):
        ContainerInstaller(state)


@pytest.mark.parametrize("profile,go2,camera", [
    ("arm-only", False, False), ("arm-go2", True, False), ("full", True, True)])
def test_native_profile_survives_regeneration(local_state, monkeypatch, profile, go2, camera):
    state = local_state(roles=("robot",), dds=DdsSettings(domain_id=1, interface="tailscale0"))
    copy_role_configs(state)
    monkeypatch.setenv("ELESIM_ROBOT_PROFILE", profile)
    monkeypatch.setenv("ELESIM_ROBOT_CLAW", "0")
    monkeypatch.setenv("ELESIM_ROBOT_BAUDRATE", "57600")
    setup = installer.Installer(state, dry_run=True)
    written = configuration.generate_role_configs(setup.state, robot_profile=setup.profile)["robot"]
    original = yaml.safe_load(written.read_text())
    original["go2"]["fallback_rpy"] = [0.1, 0., 0.]
    written.write_text(yaml.safe_dump(original))
    monkeypatch.delenv("ELESIM_ROBOT_PROFILE")
    again = installer.Installer(setup.state, dry_run=True)
    configuration.generate_role_configs(again.state)
    raw = yaml.safe_load(written.read_text())
    assert raw["runtime"]["use_go2"] is raw["go2"]["enabled"] is again.use_go2 is go2
    assert raw["camera"]["enabled"] is camera
    assert raw["arm"]["baudrate"] == 57600 and raw["arm"]["claw_enabled"] is False
    assert raw["go2"]["fallback_rpy"] == [0.1, 0., 0.]
    robot, _ = again._write_robot_service_units()
    assert ("BindsTo=elesim-unitree-bridge.service" in robot.read_text()) is go2


@pytest.mark.parametrize("key,value", [
    ("PROFILE", "unknown"), ("CLAW", "false"), ("BAUDRATE", "0"),
    ("DEVICE", "/dev/../tmp/path"), ("IMU_DEVICE", "ttyACM0")])
def test_invalid_robot_profile_options_are_rejected(key, value):
    from elesim_setup.robot_profile import RobotProfile
    with pytest.raises(ValueError):
        RobotProfile.from_env({"ELESIM_ROBOT_" + key: value})


def test_roll_upgrade_keeps_explicit_limits_and_migrates_implicit_pair():
    import math

    target = dict(roll_q_min_rad=-math.pi, roll_q_max_rad=math.pi,
                  roll_u_min=-180., roll_u_max=540.)
    old = dict(roll_q_min_rad=-math.pi/2, roll_q_max_rad=math.pi/2)
    for previous, expected in (
        (old, target),
        (target, target),
        (dict(old, roll_u_min=0., roll_u_max=360.), dict(old, roll_u_min=0., roll_u_max=360.)),
        (dict(old, roll_q_max_rad=1.), dict(old, roll_q_max_rad=1., roll_u_min=0., roll_u_max=360.)),
    ):
        for merged in (dict(previous), {**target, **previous}):
            configuration.migrate_robot_roll(merged, previous, target)
            assert merged == expected
