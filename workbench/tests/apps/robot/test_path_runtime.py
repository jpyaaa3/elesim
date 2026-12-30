"""Lease and state transitions for Robot's prepared arm protocol."""

import time
from itertools import count

import pytest

from elesim_protocol import SimMappingConfig, make_envelope
from elesim_robot.config import HardwareConfig
from elesim_robot.runtime import RobotRuntime

from .test_native_motion_limits import controller_library, make_arm, wait_until


@pytest.fixture
def staged(controller_library):
    arm, sdk = make_arm(controller_library)
    rt = RobotRuntime(mapping=SimMappingConfig(), hardware_config=HardwareConfig())
    rt.hw = arm
    rt.grant_lease("pilot", "run")
    seq = count(1)

    def send(command="target", lease="run", **data):
        return rt.apply(make_envelope("motion_command", "pilot", target_id="robot",
                        payload=dict(command=command, **data), seq=next(seq), lease_id=lease))

    def path(op, key="a", **data):
        return send(source="curobo", arm_path=dict(id=key, op=op, **data))[0]

    try:
        assert send("torque_on")[0]
        wait_until(lambda: arm.snapshot().valid)
        home = rt.state()["q"]
        assert path("chunk", offset=0, count=4, period_us=10000, points=[home]*2)
        assert rt.state()["arm_path"] == dict(id="a", received=2, consumed=0, state="loading")
        yield rt, path, send, sdk, home
    finally:
        rt.close()


@pytest.mark.parametrize("mistake", ["gap", "count", "period", "invalid_q", "early_start"])
def test_incomplete_upload_never_moves(staged, mistake):
    rt, path, _, sdk, home = staged
    if mistake == "early_start":
        assert not path("start", start_q=home)
    else:
        data = dict(offset=2, count=4, period_us=10000, points=[home]*2)
        data.update({"gap": dict(offset=3, points=[home]), "count": dict(count=5),
                     "period": dict(period_us=20000),
                     "invalid_q": dict(points=[home, [0., 100., 0., 0.]])}[mistake])
        assert not path("chunk", **data)
    assert rt.state()["arm_path"]["state"] == "aborted"
    assert rt.hw.stream_consumed() == -1
    assert not path("start", start_q=home)
    assert not sdk.fake_arm_writes()


@pytest.mark.parametrize("action", ["start", "manual", "lease", "moved", "expired", "fault"])
def test_ready_path_is_bound_to_fresh_start_and_owner(staged, action):
    rt, path, send, sdk, home = staged
    assert path("chunk", offset=2, count=4, period_us=10000, points=[home]*2)
    assert rt.state()["arm_path"] == dict(id="a", received=4, consumed=0, state="ready")
    assert not path("start", key="b", start_q=home)
    assert not send("set_arm_profile", profile="compliant")[0]
    assert not send(lease="stale", source="curobo", arm_path=dict(op="start", id="a", start_q=home))[0]
    assert not sdk.fake_arm_writes()
    if action == "start":
        assert path("start", start_q=home)
        wait_until(lambda: rt.state()["arm_path"]["state"] == "completed")
        assert rt.state()["arm_path"]["consumed"] == 4
        assert path("keepalive")  # In flight while completion telemetry crossed.
    elif action == "manual":
        assert send(source="manual_arm", q=[-.09, -.4, 0., 0.])[0]
        assert sdk.fake_arm_writes() == 1
        assert "arm_path" not in rt.state()
    elif action == "lease":
        rt.revoke_lease()
        rt.grant_lease("pilot", "run")
    elif action == "moved":
        sdk.fake_set_position(2, 2200)
        wait_until(lambda: rt.hw.snapshot().ticks[2] == 2200)
    elif action == "expired":
        rt.clock = lambda: time.monotonic()+6
        rt.tick()
        assert rt.state()["arm_path"]["state"] == "aborted"
    elif action == "fault":
        sdk.fake_miss(2)
        wait_until(lambda: rt.hw.snapshot().communication_hold)
        sdk.fake_miss(0)
        rt.tick()
        assert rt.state()["arm_path"]["state"] == "aborted"
    before = sdk.fake_arm_writes()
    assert not path("start", start_q=home)
    assert sdk.fake_arm_writes() == before
    if action == "moved":
        assert rt.state()["arm_path"]["state"] == "aborted"
