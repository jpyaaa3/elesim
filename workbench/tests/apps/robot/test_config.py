from __future__ import annotations

from configparser import ConfigParser
import tempfile
from pathlib import Path

import pytest
import yaml

from elesim_robot.config import load_config


ROOT = next(path for path in Path(__file__).resolve().parents if (path / "payload").is_dir())


def _load_document(document: dict) -> object:
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "robot.yaml"
        path.write_text(yaml.safe_dump(document), encoding="utf-8")
        return load_config(path)


def test_checked_in_default_config_is_valid() -> None:
    config = load_config(ROOT / "payload/config/robot/default.yaml")
    assert config.arm.baudrate == 1_000_000
    assert config.dds.security_profile == "trusted-network"
    assert config.arm.claw_enabled is True
    assert config.camera.topic.startswith("/")
    assert config.camera.backend == "zed"
    assert config.camera.right_topic == "/elesim/robot_go2/rgbd/right"
    assert config.camera.rotate_180 is False
    assert config.safety.command_deadman_s > 0.0
    assert config.go2.network_interface != config.dds.network_interface
    assert config.go2.ros_domain_id != config.dds.domain_id


def test_optional_imu_serial_device():
    raw = yaml.safe_load((ROOT / "payload/config/robot/default.yaml").read_text())
    raw["runtime"]["imu_device"] = "/dev/serial/by-id/teensy"
    assert _load_document(raw).imu_device == "/dev/serial/by-id/teensy"
    raw["runtime"].pop("imu_device")
    assert _load_document(raw).imu_device == ""
    for invalid in (True, "ttyACM0", raw["runtime"]["device"]):
        raw["runtime"]["imu_device"] = invalid
        with pytest.raises(ValueError, match="imu_device"):
            _load_document(raw)


def test_legacy_camera_config_keeps_realsense_backend():
    raw = yaml.safe_load((ROOT / "payload/config/robot/default.yaml").read_text())
    raw["schema_version"] = 4
    raw["camera"].pop("backend")
    raw["camera"].pop("right_topic")
    raw["camera"].pop("rotate_180")
    camera = _load_document(raw).camera
    assert camera.backend == "realsense"
    assert camera.right_topic == ""
    assert camera.rotate_180 is False


def test_unknown_camera_backend_is_rejected_before_hardware_io():
    raw = yaml.safe_load((ROOT / "payload/config/robot/default.yaml").read_text())
    raw["camera"]["backend"] = "unknown"
    with pytest.raises(ValueError, match="camera.backend"):
        _load_document(raw)


@pytest.mark.parametrize("name,value", [
    ("max_linear_m_s", 0), ("max_roll_rad_s", -1),
    ("max_bend_rad_s", float("inf")), ("claw_open_deg", 0),
    ("claw_closed_deg", 360), ("claw_open_deg", 230),
    ("claw_contact_load_permille", 1001), ("claw_contact_stall_s", 0),
    ("claw_stall_position_ticks", 0),
])
def test_bad_motion_limits_or_claw_calibration_fail_before_motor_io(name, value):
    raw = yaml.safe_load((ROOT / "payload/config/robot/default.yaml").read_text())
    raw["arm"][name] = value
    reason = "open/closed positions must differ" if (name, value) == ("claw_open_deg", 230) else name
    with pytest.raises(ValueError, match=reason):
        _load_document(raw)


def test_systemd_accounts_match_the_default_ipc_peer_identities() -> None:
    config = load_config(ROOT / "payload/config/robot/default.yaml")
    units = ROOT / "payload/runtime/native/robot/systemd"

    def service(name):
        # A systemd unit can repeat After= for multiple dependencies.
        unit = ConfigParser(interpolation=None, strict=False)
        unit.optionxform = str
        unit.read(units / name, encoding="utf-8")
        return unit["Service"]

    robot = service("elesim-robot.service")
    bridge = service("elesim-unitree-bridge.service")
    assert robot["User"] == config.go2.ipc_robot_user
    assert robot["SupplementaryGroups"] == config.go2.ipc_bridge_user
    assert bridge["User"] == bridge["Group"] == config.go2.ipc_bridge_user
    assert bridge["Type"] == "notify"
    assert bridge["NotifyAccess"] == "main"


def test_public_config_uses_sros2_and_static_vpn_discovery() -> None:
    config = load_config(ROOT / "payload/config/robot/public.example.yaml")

    assert config.dds.security_profile == "sros2"
    assert config.dds.discovery_mode == "static"
    assert config.dds.static_peers == ("10.8.0.1",)
    assert config.dds.network_interface == "wg0"
    assert config.camera.topic == "/elesim/robot_go2/rgbd/frame"


def test_unknown_top_level_section_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown robot config keys"):
        _load_document({"schema_version": 2, "surprise": {}})


def test_unknown_nested_key_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown arm config keys"):
        _load_document({"schema_version": 5, "arm": {"typo_current_limit": 10}})


@pytest.mark.parametrize("schema", (None, 0, 1, 2, 3, 6, "5"))
def test_schema_version_must_be_supported(schema: object) -> None:
    with pytest.raises(ValueError, match="schema_version"):
        _load_document({"schema_version": schema})


def test_invalid_safety_bounds_are_rejected() -> None:
    with pytest.raises(ValueError, match="command_deadman_s"):
        _load_document(
            {
                "schema_version": 5,
                "safety": {"command_deadman_s": 0.0},
            }
        )


@pytest.mark.parametrize(
    "dds, go2, error",
    (
        (
            {"domain_id": 0, "network_interface": "eth0"},
            {
                "enabled": True,
                "ros_workspace": "/opt/unitree_ros2",
                "ros_domain_id": 1,
                "network_interface": "eth0",
            },
            "network_interface must differ",
        ),
        (
            {"domain_id": 7, "network_interface": "tailscale0"},
            {
                "enabled": True,
                "ros_workspace": "/opt/unitree_ros2",
                "ros_domain_id": 7,
                "network_interface": "eth0",
            },
            "ros_domain_id must differ",
        ),
        (
            {"domain_id": 0, "network_interface": "tailscale0"},
            {
                "enabled": True,
                "ros_workspace": "/opt/unitree_ros2",
                "ros_domain_id": None,
                "network_interface": "eth0",
            },
            "ros_domain_id is required",
        ),
        (
            {"domain_id": 0, "network_interface": "tailscale0"},
            {
                "enabled": True,
                "ros_workspace": "~/ros2_ws",
                "ros_domain_id": 1,
                "network_interface": "eth0",
            },
            "ros_workspace must be an absolute path",
        ),
        (
            {"domain_id": 0, "network_interface": "tailscale0"},
            {
                "enabled": True,
                "ros_workspace": "/opt/unitree_ros2",
                "ros_domain_id": 1,
                "network_interface": "eth0",
                "ipc_robot_user": "same-user",
                "ipc_bridge_user": "same-user",
            },
            "IPC users must differ",
        ),
        (
            {"domain_id": 0, "network_interface": "tailscale0"},
            {
                "enabled": True,
                "ros_workspace": "/opt/unitree_ros2",
                "ros_domain_id": 1,
                "network_interface": "eth 0",
            },
            "must be one interface name",
        ),
    ),
)
def test_active_go2_requires_a_separate_dds_graph(
    dds: dict[str, object],
    go2: dict[str, object],
    error: str,
) -> None:
    with pytest.raises(ValueError, match=error):
        _load_document(
            {
                "schema_version": 5,
                "runtime": {"use_go2": True},
                "dds": dds,
                "go2": go2,
            }
        )


def test_disabled_go2_does_not_require_network_separation() -> None:
    config = _load_document(
        {
            "schema_version": 5,
            "runtime": {"use_go2": False},
            "go2": {"enabled": True},
        }
    )
    assert config.use_go2 is False


def test_v4_config_ignores_legacy_claw_current_threshold() -> None:
    config = _load_document(
        {
            "schema_version": 4,
            "arm": {"claw_contact_current_ma": 800},
            "runtime": {"use_go2": False},
        }
    )
    assert config.arm.claw_contact_load_permille == 250


def test_offline_report_never_opens_bus_and_checks_optional_abi(monkeypatch):
    from elesim_robot.main import hardware_report
    from elesim_robot.arm import dynamixel
    config = _load_document({"schema_version": 5, "runtime": {"use_go2": False, "device": "/dev/null"},
                             "arm": {"claw_enabled": False}, "camera": {"enabled": False}})
    monkeypatch.setattr(dynamixel, "_load_library", lambda path: object())
    report = hardware_report(config)
    assert report["motor_ids"] == [1, 2, 3, 4] and not report["go2"]
    assert report["issues"] == ["native controller lacks four-motor support"]


@pytest.mark.parametrize("value", [True, "123", [1, 2], [False, 1, 2], [0., 0., float("nan")]])
def test_invalid_fallback_rejected(value):
    with pytest.raises(ValueError):
        _load_document({"schema_version": 5, "runtime": {"use_go2": False},
                        "go2": {"fallback_rpy": value}})


def test_motor_gain_defaults_and_legacy_config():
    raw = yaml.safe_load((ROOT / "payload/config/robot/default.yaml").read_text())
    gains = _load_document(raw).arm.motor_gains
    assert [(g.position_p, g.position_i, g.position_d) for g in gains] == [
        (1200, 0, 0), (1200, 0, 0), (1200, 0, 4), (1200, 0, 2),
    ]
    assert all((g.velocity_p, g.velocity_i) == (100, 1920) for g in gains)
    raw["arm"]["motor_gains"]["3"]["position"] = {"p": 800, "i": 0, "d": 0}
    override = _load_document(raw).arm.motor_gains[2]
    assert (override.position_p, override.position_d) == (800, 0)
    raw["arm"].pop("motor_gains")
    assert _load_document(raw).arm.motor_gains == gains


def test_optional_mode5_current_is_independent_of_safety_cutoff():
    raw = yaml.safe_load((ROOT / "payload/config/robot/default.yaml").read_text())
    arm = raw["arm"]
    arm.update(current_limit_ma=2500, roll_current_limit_ma=4400)
    arm["motor_gains"]["2"]["goal_current_ma"] = 4400
    arm["motor_gains"]["3"]["goal_current_ma"] = 300
    arm["motor_gains"]["4"]["goal_current_ma"] = 0
    config = _load_document(raw).arm
    assert [g.goal_current_ma for g in config.motor_gains] == [None, 4400, 300, 0]
    assert (config.current_limit_ma, config.roll_current_limit_ma) == (2500, 4400)
    arm["motor_gains"]["1"]["goal_current_ma"] = 2501
    with pytest.raises(ValueError, match="goal_current_ma"):
        _load_document(raw)


@pytest.mark.parametrize("invalid", [-1, 1, 2, 5507, True, 300.0, "300", None])
def test_mode5_invalid_startup_current_rejected(invalid):
    raw = yaml.safe_load((ROOT / "payload/config/robot/default.yaml").read_text())
    raw["arm"]["motor_gains"]["3"]["goal_current_ma"] = invalid
    with pytest.raises(ValueError, match="motor_gains.3.goal_current_ma|motor_gains.3: goal_current_ma"):
        _load_document(raw)


@pytest.mark.parametrize("invalid", [-1, 16384, 1.5, True, "800", None])
def test_motor_gains_reject_invalid_registers(invalid):
    raw = yaml.safe_load((ROOT / "payload/config/robot/default.yaml").read_text())
    raw["arm"]["motor_gains"]["3"]["position"]["p"] = invalid
    with pytest.raises(ValueError, match="motor_gains.3"):
        _load_document(raw)


def test_motor_gain_ids_and_register_layout():
    raw = yaml.safe_load((ROOT / "payload/config/robot/default.yaml").read_text())
    axes = raw["arm"]["motor_gains"]
    axes[2] = axes.pop("2")
    axes[2]["position"]["i"] = 123
    assert _load_document(raw).arm.motor_gains[1].position_i == 123
    axes[2]["velocity"]["d"] = 1
    with pytest.raises(ValueError, match="velocity PI"):
        _load_document(raw)
    axes["5"] = axes.pop(2)
    with pytest.raises(ValueError, match="motor IDs"):
        _load_document(raw)
