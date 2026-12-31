from __future__ import annotations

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
        arm=SimpleNamespace(claw_enabled=True),
        safety=SimpleNamespace(telemetry_period_s=0.1),
        device="",
        go2=Go2HardwareConfig(enabled=True),
    )


def _patch_startup(monkeypatch: pytest.MonkeyPatch, *, camera_enabled: bool) -> None:
    monkeypatch.setattr(FakeClient, "latest", None)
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


@pytest.mark.parametrize("stop_fails", [False, True], ids=["clean-stop", "stop-also-fails"])
def test_camera_start_failure_stops_camera_and_closes_runtime_and_peer(
    stop_fails: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_startup(monkeypatch, camera_enabled=True)

    class OpenRuntime:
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
    assert set(FakeClient.latest.descriptor.capabilities) == {"motion.arm", "motion.go2", "motion.go2.sit.v1", "stream.rgbd"}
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


def test_stationary_camera_sample_is_optional_top_level_telemetry(monkeypatch):
    _patch_startup(monkeypatch, camera_enabled=True)
    sample = dict(seq=17, stamp=123., calibration_id="cal", up_optical=[0., -1., 0.])
    sent = []

    class Client(FakeClient):
        def heartbeat(self):
            pass

        def receive(self, **kwargs):
            if len(sent) == 2:
                raise KeyboardInterrupt
            return ()

        def send(self, kind, *, payload, target_id, lease_id):
            assert (kind, target_id, lease_id) == ("telemetry", "pilot", "active")
            sent.append(payload)

    def camera(*args, **kwargs):
        status = iter([dict(healthy=True, slam_gravity=sample), dict(healthy=True)])
        return SimpleNamespace(start=lambda: None, stop=lambda: None, submit_arm=lambda q: None,
                               status=lambda: next(status))

    runtime = SimpleNamespace(
        open=lambda: None, close=lambda: None, tick=lambda: None, state=dict,
        pilot_id="pilot", active_lease="active", camera_arm_measurement=lambda: None,
    )
    monkeypatch.setattr(robot_main, "PeerClient", Client)
    monkeypatch.setattr(robot_main, "RobotRuntime", lambda **kwargs: runtime)
    monkeypatch.setattr(robot_main, "CameraPublisherProcess", camera)
    monkeypatch.setattr(robot_main, "publish_mirror_telemetry", lambda *a: None)
    monkeypatch.setattr(robot_main, "time", SimpleNamespace(monotonic=iter([1., 2.]).__next__))
    robot_main._run()
    assert sent == [{"camera": {"healthy": True}, "slam_gravity": sample},
                    {"camera": {"healthy": True}}]
