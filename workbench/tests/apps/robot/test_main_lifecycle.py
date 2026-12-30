from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

import elesim_robot.main as robot_main
from elesim_robot.go2.config import Go2HardwareConfig


def _config(*, camera_enabled: bool) -> SimpleNamespace:
    return SimpleNamespace(
        endpoint_id="robot-a",
        camera=SimpleNamespace(
            enabled=camera_enabled,
            backend="zed",
            topic="/elesim/robot/rgbd",
            right_topic="/elesim/robot/rgbd/right",
            rotate_180=True,
            width=640,
            height=480,
            fps=30,
        ),
        dds=SimpleNamespace(security_profile="trusted-network"),
        rgbd=SimpleNamespace(format="encoded-rgbd-v1"),
        use_go2=True,
        mapping=object(),
        arm=SimpleNamespace(claw_enabled=True, baudrate=1000000),
        safety=SimpleNamespace(telemetry_period_s=0.1),
        device="",
        go2=Go2HardwareConfig(enabled=True),
    )


def _patch_startup(monkeypatch: pytest.MonkeyPatch, *, camera_enabled: bool) -> None:
    monkeypatch.setattr(FakeClient, "latest", None)
    monkeypatch.setattr(robot_main, "managed_robot", lambda config: config)
    args = SimpleNamespace(
        config="unused.yaml",
        id="",
        device="",
        rgbd_topic="",
        camera=None,
    )
    parser = SimpleNamespace(parse_args=lambda: args)
    monkeypatch.setattr(robot_main, "_parser", lambda: parser)
    monkeypatch.setattr(
        robot_main,
        "load_config",
        lambda _path: _config(camera_enabled=camera_enabled),
    )
    monkeypatch.setattr(
        robot_main,
        "create_go2_client_if_enabled",
        lambda _config, _safety, *, use_go2: object() if use_go2 else None,
    )


class FakeClient:
    latest: "FakeClient | None" = None

    def __init__(self, *_args, **_kwargs) -> None:
        type(self).latest = self
        self.descriptor = _args[0]
        self.node = SimpleNamespace(identity=SimpleNamespace(boot_id="boot-a"))
        self.close_count = 0

    def close(self) -> None:
        self.close_count += 1


def test_bridge_start_failure_closes_runtime_and_dds_peer(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_startup(monkeypatch, camera_enabled=False)

    class BridgeUnavailableRuntime:
        latest: "BridgeUnavailableRuntime | None" = None

        def __init__(self, **_kwargs) -> None:
            type(self).latest = self
            self.close_count = 0

        def open(self) -> None:
            raise RuntimeError("bridge unavailable")

        def close(self) -> None:
            self.close_count += 1

    monkeypatch.setattr(robot_main, "PeerClient", FakeClient)
    monkeypatch.setattr(robot_main, "RobotRuntime", BridgeUnavailableRuntime)

    with pytest.raises(RuntimeError, match="bridge unavailable"):
        robot_main._run()

    assert BridgeUnavailableRuntime.latest is not None
    assert BridgeUnavailableRuntime.latest.close_count == 1
    assert FakeClient.latest is not None
    assert FakeClient.latest.close_count == 1


@pytest.mark.parametrize("system", ["demo_robot", "elesim_demo"])
def test_demo_logs_currents_before_any_pilot_connection(monkeypatch, system, tmp_path):
    import yaml
    source = Path(__file__).resolve().parents[4] / "payload/config/robot/default.yaml"
    data = yaml.safe_load(source.read_text())
    data["dds"]["system_id"] = system
    config = tmp_path / "installed.yaml"
    config.write_text(yaml.safe_dump(data))
    args = ["elesim_robot.main", "--config", str(config)]
    monkeypatch.setattr("sys.argv", args)
    monkeypatch.setattr(robot_main, "create_go2_client_if_enabled", lambda *a, **kw: None)
    monkeypatch.setattr(robot_main, "CameraPublisherProcess", lambda *a, **kw: None)
    events = []

    class Runtime:
        def __init__(self, **kwargs):
            arm = kwargs["hardware_config"]
            assert arm.current_limit_ma == 4400
            assert arm.roll_current_limit_ma == 4400
            self.hw = SimpleNamespace(start_current_log=lambda: events.append("current"))

        def open(self):
            events.append("open")

        def close(self):
            events.append("close")

    class OfflineClient(FakeClient):
        def heartbeat(self):
            events.append("heartbeat")
            raise KeyboardInterrupt

    monkeypatch.setattr(robot_main, "PeerClient", OfflineClient)
    monkeypatch.setattr(robot_main, "RobotRuntime", Runtime)
    robot_main._run()
    assert events == ["open", "current", "heartbeat", "close"]


@pytest.mark.parametrize("stop_fails", [False, True], ids=["clean-stop", "stop-also-fails"])
def test_camera_start_failure_stops_camera_and_closes_runtime_and_peer(
    stop_fails: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_startup(monkeypatch, camera_enabled=True)

    class OpenRuntime:
        hw = None
        latest: "OpenRuntime | None" = None

        def __init__(self, **_kwargs) -> None:
            type(self).latest = self
            self.open_count = 0
            self.close_count = 0

        def open(self) -> None:
            self.open_count += 1

        def close(self) -> None:
            self.close_count += 1

    class FailingCamera:
        latest: "FailingCamera | None" = None

        def __init__(self, *_args, **_kwargs) -> None:
            type(self).latest = self
            self.kwargs = _kwargs
            self.start_count = 0
            self.stop_count = 0

        def start(self) -> None:
            self.start_count += 1
            raise RuntimeError("camera start failed")

        def stop(self) -> None:
            self.stop_count += 1
            if stop_fails:
                raise OSError("camera stuck")

    monkeypatch.setattr(robot_main, "PeerClient", FakeClient)
    monkeypatch.setattr(robot_main, "RobotRuntime", OpenRuntime)
    monkeypatch.setattr(robot_main, "CameraPublisherProcess", FailingCamera)

    with pytest.raises(RuntimeError, match="camera start failed") as error:
        robot_main._run()

    if stop_fails:
        assert "camera stop" in str(error.value) and "camera stuck" in str(error.value)
        assert str(error.value.__cause__) == "camera start failed"
    assert FailingCamera.latest is not None
    assert FailingCamera.latest.start_count == 1
    assert FailingCamera.latest.stop_count == 1
    assert FailingCamera.latest.kwargs["right_topic"] == "/elesim/robot/rgbd/right"
    assert FailingCamera.latest.kwargs["rotate_180"] is True
    assert FakeClient.latest.descriptor.role == "robot"
    assert set(FakeClient.latest.descriptor.capabilities) == {
        "motion.arm", "motion.go2", "motion.go2.sit.v1", "stream.rgbd",
        "arm.demo-measured.v1", "motion.demo-sport.v1",
    }
    assert FakeClient.latest.descriptor.streams["rgbd_right"].endpoint == "/elesim/robot/rgbd/right"
    assert OpenRuntime.latest is not None
    assert OpenRuntime.latest.open_count == 1
    assert OpenRuntime.latest.close_count == 1
    assert FakeClient.latest is not None
    assert FakeClient.latest.close_count == 1


def test_transient_dds_loss_keeps_robot_safety_loop_alive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_startup(monkeypatch, camera_enabled=False)

    events = []

    class RuntimeWithSafetyLoop:
        hw = None
        latest: "RuntimeWithSafetyLoop | None" = None

        def __init__(self, **_kwargs) -> None:
            type(self).latest = self
            self.active_lease = "lease-1"
            self.pilot_id = "pilot-a"
            self.close_count = 0

        def open(self) -> None:
            return None

        def revoke_lease(self) -> None:
            events.append("revoke")
            self.active_lease = ""
            self.pilot_id = ""

        def tick(self) -> None:
            events.append("tick")

        def close(self) -> None:
            self.close_count += 1

    class FlakyClient(FakeClient):
        receive_count = 0

        def heartbeat(self) -> None:
            return None

        def receive(self, *, timeout_ms: int = 0):
            del timeout_ms
            type(self).receive_count += 1
            if type(self).receive_count == 1:
                raise robot_main.DdsTransportError("target peer disappeared")
            raise KeyboardInterrupt

    monkeypatch.setattr(robot_main, "PeerClient", FlakyClient)
    monkeypatch.setattr(robot_main, "RobotRuntime", RuntimeWithSafetyLoop)

    robot_main._run()

    assert RuntimeWithSafetyLoop.latest is not None
    assert events[:2] == ["revoke", "tick"]
    assert events.count("revoke") == 1
    assert FlakyClient.receive_count == 2
    assert FlakyClient.latest.close_count == 1
    assert RuntimeWithSafetyLoop.latest.close_count == 1


@pytest.mark.parametrize("system", ["demo", "demo_sim", "elesim_demo_sim", "elesim_demo_trial", "other"])
def test_managed_roles_reject_non_robot_graph_before_io(monkeypatch, tmp_path, system):
    import yaml
    from elesim_robot.go2 import unitree_bridge_daemon as bridge
    source = Path(__file__).resolve().parents[4] / "payload/config/robot/default.yaml"
    raw = yaml.safe_load(source.read_text())
    raw["dds"]["system_id"] = system
    installed = tmp_path / "installed.yaml"
    installed.write_text(yaml.safe_dump(raw))
    monkeypatch.setattr("sys.argv", ["role", "--config", str(installed)])
    monkeypatch.setattr(robot_main, "RobotRuntime", lambda **kw: pytest.fail("opened Robot"))
    monkeypatch.setattr(bridge, "_ensure_workspace_environment", lambda *a, **kw: pytest.fail("started Unitree"))
    monkeypatch.setattr(bridge.signal, "signal", lambda *_: None)
    for role in (robot_main, bridge):
        with pytest.raises(ValueError, match="requires demo_robot"):
            role._run()


def test_managed_robot_preserves_site_settings_and_prevents_posture_changes():
    from dataclasses import replace
    from elesim_robot.exhibition import managed_robot
    cfg = robot_main.load_config(Path(__file__).resolve().parents[4] / "payload/config/robot/default.yaml")
    cfg = replace(cfg, dds=replace(cfg.dds, system_id="demo_robot"),
                  arm=replace(cfg.arm, current_limit_ma=2500, baudrate=57600),
                  go2=replace(cfg.go2, shutdown_mode="damp", stand_on_start="stand_up"))
    active = managed_robot(cfg)
    assert active.go2.shutdown_mode == "stop"
    assert active.go2.stand_on_start == active.go2.gait_on_start == "none"
    assert active.arm.baudrate == 57600
    assert active.arm.current_limit_ma == active.arm.roll_current_limit_ma == 2500
