"""Robot configuration, authenticated relay and lifetime without any devices."""
from dataclasses import asdict, replace
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pytest
import yaml

from elesim_protocol.lidar import LidarScan
from elesim_protocol.messages import CAPABILITY_LIDAR
from elesim_robot import main
from elesim_robot.go2 import lidar_relay
from elesim_robot.go2.lidar_cloud import LidarConfig
from .test_config import ROOT, _load_document
from .test_main_lifecycle import FakeClient, _config, _patch_startup


_CONFIG = LidarConfig("synthetic_cloud", tuple(np.eye(4).ravel().tolist()), .002, .001, True)
_BRIDGE = uuid4().hex


def _settings():
    return yaml.safe_load((ROOT / "payload/config/robot/default.yaml").read_text())


def test_text_false_cannot_enable_a_private_subscriber():
    raw = _settings()
    raw["go2"]["enabled"] = "false"
    with pytest.raises(ValueError, match="go2.enabled"):
        _load_document(raw)


def test_profile_is_explicit_and_uses_an_independent_socket():
    raw = _settings()
    assert _load_document(raw).go2.lidar is None
    raw["go2"]["lidar"] = asdict(_CONFIG)
    go2 = _load_document(raw).go2
    assert go2.lidar == _CONFIG
    assert go2.lidar_socket_path == go2.ipc_socket_path + ".lidar"


@pytest.mark.parametrize("fault", ("unmeasured", "unknown", "inactive", "no_go2", "legacy", "boolean"))
def test_bad_profile_is_never_enabled(fault):
    raw = _settings()
    profile = asdict(_CONFIG)
    raw["go2"]["lidar"] = profile
    if fault == "unmeasured":
        del profile["body_from_lidar"]
    elif fault == "unknown":
        profile["topic"] = "/odom"
    elif fault == "inactive":
        raw["go2"]["enabled"] = False
    elif fault == "no_go2":
        raw["runtime"]["use_go2"] = False
    elif fault == "legacy":
        raw["schema_version"] = 4
    elif fault == "boolean":
        raw["go2"]["lidar"] = True
    with pytest.raises(ValueError, match="lidar"):
        _load_document(raw)


def test_relay_only_rebinds_the_authenticated_measurement(monkeypatch):
    writes = []
    connected = True
    closed = []
    def publish(sample):
        writes.append(sample)
        return len(writes) > 1  # transport loss is local to this observation

    def factory(**kwargs):
        assert kwargs == dict(endpoint_id="robot", boot_id="robot-boot", settings=1)
        return SimpleNamespace(publish=publish, close=lambda: closed.append(True))

    monkeypatch.setattr(lidar_relay, "DdsLidarPublisher", factory)
    monkeypatch.setattr(lidar_relay.LidarClient, "start", lambda _: None)
    relay = lidar_relay.RobotLidar(
        _CONFIG, "/tmp/unused", settings=1, endpoint_id="robot", boot_id="robot-boot",
        bridge_boot_id=_BRIDGE, expected_uid=0, connected=lambda: connected)
    scan = LidarScan("unitree", _BRIDGE, 7, 1.002, _CONFIG.calibration_id, np.eye(4),
                     np.ones((100, 3)), 1., "unitree_ros", .001, deskewed=True)
    relay.start()
    bad = (
        dict(source_id="robot"), dict(source_boot_id=uuid4().hex), dict(calibration_id="other"),
        dict(xyz_m=scan.xyz_m[:59]), dict(ts=1.), dict(raw_time_s=.999),
        dict(body_from_lidar=np.eye(4)+.01), dict(uncertainty_s=0.), dict(clock_kind="other"),
        dict(deskewed=False), dict(point_time_s=np.zeros(100)),
    )
    for change in bad:
        relay._on_scan(replace(scan, **change))
    connected = False
    relay._on_scan(scan)
    assert writes == []
    connected = True
    relay._on_scan(scan)
    relay._on_scan(replace(scan, seq=8))
    relay.close()
    relay.close()
    assert closed == [True]
    assert relay.diagnostics["rejected"] == len(bad)+1
    assert relay.diagnostics["errors"] == relay.diagnostics["published"] == 1
    assert writes[1] == replace(scan, seq=8, source_id="robot", source_boot_id="robot-boot")


@pytest.mark.parametrize("start_failure", (False, True))
def test_main_pins_the_hello_boot_and_closes_motion_first(monkeypatch, start_failure):
    _patch_startup(monkeypatch, camera_enabled=False)
    cfg = _config(camera_enabled=False)
    cfg.go2 = replace(cfg.go2, lidar=_CONFIG)
    bridge = SimpleNamespace(connected=False, bridge_boot_id="")
    events = []

    class Runtime:
        go2 = bridge

        def __init__(self, **kwargs):
            assert kwargs["go2_bridge"] is bridge

        def open(self):
            self.go2.connected = True
            self.go2.bridge_boot_id = _BRIDGE

        def close(self):
            events.append("motion")

    class Relay:
        def __init__(self, profile, path, **kwargs):
            assert profile == _CONFIG and path == cfg.go2.lidar_socket_path
            assert kwargs["bridge_boot_id"] == _BRIDGE and kwargs["expected_uid"] == 42
            assert kwargs["endpoint_id"] == cfg.endpoint_id and kwargs["boot_id"] == "boot-a"
            self.connected = kwargs["connected"]

        def start(self):
            assert self.connected()
            bridge.bridge_boot_id = uuid4().hex
            assert not self.connected()
            if start_failure:
                raise RuntimeError("publisher failed")

        def close(self):
            events.append("sensor")
            if start_failure:
                raise RuntimeError("close failed")

    def interrupt(_):
        raise KeyboardInterrupt()

    monkeypatch.setattr(main, "load_config", lambda _: cfg)
    monkeypatch.setattr(main, "create_go2_client_if_enabled", lambda *a, **kw: bridge)
    monkeypatch.setattr(main, "resolve_user_uid", lambda _: 42)
    monkeypatch.setattr(main, "RobotRuntime", Runtime)
    monkeypatch.setattr(main, "PeerClient", FakeClient)
    monkeypatch.setattr(FakeClient, "heartbeat", interrupt, raising=False)
    monkeypatch.setattr(main, "RobotLidar", Relay)
    if start_failure:
        with pytest.raises(RuntimeError, match="publisher failed.*close failed"):
            main._run()
    else:
        main._run()
    assert CAPABILITY_LIDAR in FakeClient.latest.descriptor.capabilities
    assert events == ["motion", "sensor"]
    assert FakeClient.latest.close_count == 1


def test_private_lidar_uses_control_context_and_cleanup_survives_sensor_error(monkeypatch):
    from elesim_robot.go2 import lidar_bridge
    from elesim_robot.go2.config import Go2HardwareConfig
    from elesim_robot.go2.unitree_ros2_bridge import UnitreeRos2Bridge

    events = []
    context = SimpleNamespace(ok=lambda: True, shutdown=lambda: events.append("shutdown"))
    cfg = Go2HardwareConfig(enabled=True, lidar=_CONFIG)
    backend = UnitreeRos2Bridge(cfg)

    class Sensor:
        def __init__(self, config, path, **kwargs):
            assert config is _CONFIG and path == cfg.lidar_socket_path
            assert kwargs == dict(context=context, expected_uid=42, boot_id=_BRIDGE)

        def start(self):
            events.append("sensor")

        def close(self):
            events.append("close")
            raise OSError("sensor cleanup failure")

    monkeypatch.setattr(lidar_bridge, "PrivateLidar", Sensor)
    monkeypatch.setattr(backend, "_publish_api", lambda *_: events.append("shutdown request"))
    with pytest.raises(RuntimeError):
        backend.start_lidar(boot_id=_BRIDGE, expected_uid=42)
    backend._started, backend._context = True, context
    backend.start_lidar(boot_id=_BRIDGE, expected_uid=42)
    assert events == ["sensor"]
    backend.stop()
    assert events == ["sensor", "shutdown request", "close", "shutdown"]
    assert backend._context is None and not backend._started
