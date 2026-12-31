"""Robot sends only recent, measured arm samples while its LiDAR relay is active."""
import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from elesim_protocol.payloads import validate_routed_payload, validate_slam_arm_samples
from elesim_robot import main
from elesim_robot.go2 import lidar_joints
from elesim_robot.go2.lidar_cloud import LidarConfig
from .test_main_lifecycle import FakeClient, _config, _patch_startup


_CONFIG = LidarConfig("synthetic_encoders", tuple(np.eye(4).ravel().tolist()), .002, .001, True)
_Q = (.02, -.03, .4, -.5)


@pytest.fixture
def clock(monkeypatch):
    fake = SimpleNamespace(now=100., offset=900.)
    fake.time = lambda: fake.now + fake.offset
    fake.monotonic = lambda: fake.now
    monkeypatch.setattr(lidar_joints, "time", fake)
    return fake


def _rows(history, **changes):
    state = {"q_source": "measured", **changes}
    history.attach(state)
    validate_routed_payload("telemetry", json.loads(json.dumps(state)))
    if "slam_arm_samples" not in state:
        return ()
    return validate_slam_arm_samples(state)


def test_preserves_sample_time_and_only_recent_unique_rows(clock):
    history = lidar_joints.LidarJoints()
    assert not _rows(history)
    history.submit((99.98, _Q))
    first = _rows(history)
    assert first == ((999.98, 99.98, *_Q),)
    clock.now += .01
    clock.offset += .001
    history.submit((99.98, _Q))
    assert _rows(history) == first
    for i in range(30):
        clock.now += .01
        history.submit((clock.now, (i, *_Q[1:])))
    assert [row[2] for row in _rows(history)] == list(range(14, 30))
    for _ in range(10):
        clock.now += .09
        history.submit((clock.now, _Q))
    rows = _rows(history)
    assert len(rows) == 6 and rows[0][1] >= clock.now - .5
    clock.now += .151
    assert not _rows(history)


def test_invalid_measurement_forgets_history_and_cannot_redate_cached_sample(clock):
    for fault in (None, (), (100., _Q[:-1]), (99.8, _Q), (100.1, _Q), (99.99, _Q),
                  (100., (1., *_Q[1:])), (float("nan"), _Q), (True, _Q),
                  (100., (False, *_Q[1:])), (100., (float("inf"), *_Q[1:]))):
        history = lidar_joints.LidarJoints()
        clock.now = 100.
        history.submit((100., _Q))
        assert _rows(history)
        history.submit(fault)
        assert not _rows(history)
        history.submit((100., _Q))
        assert not _rows(history)
        clock.now += .02
        history.submit((100.02, _Q))
        assert len(_rows(history)) == 1


@pytest.mark.parametrize("state", [
    {"q_source": "commanded"}, {"q_source": None}, {"hardware_read_failures": 1},
    {"read_error": "serial"}, {"safety_fault": "latched"},
])
def test_non_measured_or_faulted_state_cannot_publish_earlier_data(clock, state):
    history = lidar_joints.LidarJoints()
    history.submit((clock.now, _Q))
    assert not _rows(history, **state)
    assert not _rows(history)
    clock.now += .01
    history.submit((clock.now, _Q))
    assert len(_rows(history)) == 1


def test_step_and_cumulative_clock_drift_restart_the_batch(clock):
    history = lidar_joints.LidarJoints()
    for i in range(3):
        clock.now = 100. + i * .02
        clock.offset = 900. + i * .0012
        history.submit((clock.now, _Q))
        assert len(_rows(history)) == (1, 2, 1)[i]
    clock.offset -= .05
    assert not _rows(history)
    clock.now += .02
    history.submit((clock.now, _Q))
    assert len(_rows(history)) == 1
    clock.offset = float("nan")
    assert not _rows(history)
    clock.offset = 900.
    clock.now += .02
    history.submit((clock.now, _Q))
    assert len(_rows(history)) == 1
    clock.offset += .02
    clock.now += .02
    history.submit((clock.now, _Q))
    assert len(_rows(history)) == 1


@pytest.mark.parametrize("camera", (False, True))
@pytest.mark.parametrize("lidar", (False, True))
def test_main_uses_one_cache_lookup_per_tick_and_no_extra_hardware_poll(
    monkeypatch, clock, camera, lidar,
):
    _patch_startup(monkeypatch, camera_enabled=camera)
    cfg = _config(camera_enabled=camera)
    cfg.safety.telemetry_period_s = .03
    if lidar:
        cfg.go2 = replace(cfg.go2, lidar=_CONFIG)
    sent, captures, reads = [], [], []
    ticks = iter(range(5))

    class Client(FakeClient):
        def heartbeat(self):
            pass

        def receive(self, **kwargs):
            i = next(ticks, None)
            if i is None:
                raise KeyboardInterrupt
            clock.now = 100. + i * .02
            return ()

        def send(self, kind, *, target_id, payload, lease_id):
            assert (kind, target_id, lease_id) == ("telemetry", "pilot", "current")
            validate_routed_payload(kind, payload)
            sent.append(payload)

    def measured():
        sample = None if len(reads) == 3 else (clock.now, _Q)
        reads.append(sample)
        return sample

    runtime = SimpleNamespace(
        open=lambda: None, close=lambda: None, tick=lambda: None,
        camera_arm_measurement=measured, state=lambda: dict(q_source="measured", q=list(_Q)),
        go2=SimpleNamespace(connected=True, bridge_boot_id="bridge"),
        active_lease="current", pilot_id="pilot",
    )
    camera_process = SimpleNamespace(start=lambda: None, stop=lambda: None,
                                     submit_arm=captures.append, status=lambda: {"healthy": True})
    relay = SimpleNamespace(start=lambda: None, close=lambda: None)
    monkeypatch.setattr(main, "load_config", lambda _: cfg)
    monkeypatch.setattr(main, "resolve_user_uid", lambda _: 42)
    monkeypatch.setattr(main, "RobotLidar", lambda *a, **kw: relay)
    monkeypatch.setattr(main, "RobotRuntime", lambda **kw: runtime)
    monkeypatch.setattr(main, "CameraPublisherProcess", lambda *a, **kw: camera_process)
    monkeypatch.setattr(main, "PeerClient", Client)
    monkeypatch.setattr(main, "publish_mirror_telemetry", lambda *a: None)
    monkeypatch.setattr(main, "time", clock)
    main._run()

    assert len(reads) == (5 if camera or lidar else 0)
    assert captures == (reads if camera else [])
    assert len(sent) == 3
    if lidar:
        batches = [validate_slam_arm_samples(state) for state in sent]
        assert [[row[1] for row in batch] for batch in batches] == [
            [100.], [100., 100.02, 100.04], [100.08],
        ]
    else:
        assert all("slam_arm_samples" not in state for state in sent)
