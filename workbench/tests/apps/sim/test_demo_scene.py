"""No Genesis GPU is needed to exercise the demo's acceptance boundary."""
from types import SimpleNamespace

import numpy as np
import pytest

from elesim_protocol import SimMappingConfig
from elesim_protocol.exhibition import D100_XY, SIM_SYSTEM
from elesim_sim.demo import DemoEvaluation, DemoSimState
from elesim_sim.endpoint import SimEndpoint


def scene_state():
    return DemoSimState(SimMappingConfig(command_direction=(1, 1, 1, -1)))


def test_scene_starts_at_demo_home_without_torque_or_mirroring():
    state = scene_state()
    placements = []
    legs = list(range(12))
    body = SimpleNamespace(set_dofs_kp=lambda *a, **k: None, set_dofs_kv=lambda *a, **k: None)
    scene = SimpleNamespace(go2_entity=body, set_mock_object_pose=lambda *args: placements.append(args))
    state.set_scene(scene, legs)
    assert placements == [("cylinder_100mm", (*D100_XY,.55), (0., 0., 0.))]
    q = state.estimate_q()
    assert [q.linear_m, q.roll_rad, q.theta1_rad, q.theta2_rad] == pytest.approx(
        [-.12, 0., -np.deg2rad(34.), np.deg2rad(34.)])
    assert state.control_feedback()["torque_enabled"] is False
    args = dict(endpoint_id="sim-default", state=state, streams={}, settings=SimpleNamespace(system_id=SIM_SYSTEM))
    with pytest.raises(ValueError):
        SimEndpoint(**args, demo=True, mirror_robot_id="robot-go2")
    endpoint = SimEndpoint(**args, demo=True)
    endpoint._select_discovered_robot(None)
    assert not endpoint.mirror_robot_id
    state.apply_command(dict(command="torque_on", resume=False))
    with pytest.raises(ValueError):
        state.apply_command(dict(command="sim_reset"))
    state.observe_stamp(10.)
    state.revoke_control()
    assert not state.samples and not state.control_feedback()["torque_enabled"]
    state.apply_command(dict(command="sim_reset"))
    with pytest.raises(ValueError):
        state.apply_command(dict(command="torque_on", resume=False))
    state.set_scene(scene, legs)
    assert state.control_feedback()["demo_reset_id"] == 1


@pytest.mark.parametrize("fields", [
    {"go2_vel":[1, 0, 0]}, {"go2_sport_pose":"stand"}, {"timed_arm": {"operation":"start_hug"}},
    {"source":"manual_arm","q":[0.,0.,0.,0.]}, {"source":"slider","q":[0.]*4,"target":[0.]*3},
])
def test_sim_only_refuses_other_workflows(fields):
    state = scene_state()
    state.apply_command(dict(command="torque_on", resume=False))
    with pytest.raises(ValueError):
        state.apply_command(dict(command="target", **fields))


def test_local_path_matches_endpoint_and_rejects_changes(tmp_path):
    from elesim_sim.demo import load_d100
    import hashlib
    from elesim_protocol.exhibition import D100_FORWARD
    outbound, reverse = load_d100()
    assert outbound.shape == (2001, 4) and reverse.shape == (1469, 4)
    np.testing.assert_array_equal(reverse, outbound[:1469][::-1])
    assert hashlib.sha256(outbound.tobytes()).hexdigest() == D100_FORWARD
    changed = tmp_path / "demo.f32"
    for value in (b"", outbound.tobytes()[::-1], outbound.tobytes()+b"x"):
        changed.write_bytes(value)
        with pytest.raises(ValueError, match="Unverified"):
            load_d100(changed)
    state = scene_state()
    state.clock = lambda: 1.36
    state.observe_stamp(1.)
    with pytest.raises(ValueError, match="Stale"):
        state._accept_timed(dict(id="d100", operation="start_d100", sample_s=1., path_sha256=D100_FORWARD))


def test_grip_does_not_prove_upright_release():
    ev = DemoEvaluation()
    ev.reset("cycle")
    ev.tilt = 85.
    frame = dict(dt=.01, clearance=.1, floor=False, touch=(True, True), proper=True,
                 actual=[0,0,-.2,-.3], command=[0,0,-.2,-.3], relative=[0.,0.,0.])
    for _ in range(499):
        result = ev.update(**frame)
    assert not result["held"]
    result = ev.update(**frame)
    assert result["held"] and not result["released"]
    frame.update(clearance=0., floor=True,touch=(False,False), proper=False)
    for _ in range(25):
        assert not ev.update(**frame)["released"]
    ev.tilt = 1.
    ev.arm_contact = True
    for _ in range(25):
        assert not ev.update(**frame)["released"]
    ev.arm_contact = False
    for _ in range(19):
        assert not ev.update(**frame)["released"]
    result = ev.update(**frame)
    assert result["released"] and result["best_hold_s"] == pytest.approx(5.)
    assert result["held_fraction"] == 1. and result["held_slip_m"] == 0.
    assert not ev.update(**frame, physical_fault=True)["released"]


@pytest.mark.parametrize("system,mirror", [("demo", ""), ("demo_sim", ""), ("arbitrary", ""),
                                            ("demo_robot", "robot-go2"), ("elesim_demo", "robot-go2")])
def test_managed_sim_scene(system, mirror):
    from pathlib import Path
    from dataclasses import replace
    from elesim_sim.main import exhibition_scene
    from elesim_sim.config import load_app_config, load_runtime_role_config
    root = Path(__file__).resolve().parents[4] / "payload/config/sim"
    role = load_runtime_role_config(root / "runtime.yaml")
    role = replace(role, dds=replace(role.dds, system_id=system))
    scene, role = exhibition_scene(load_app_config(root / "config.yaml", mode="remote"), role)
    assert role.mirror_robot_id == mirror
    assert scene.go2_locomotion_config.mirror_from_host is bool(mirror)
    assert not scene.go2_locomotion_config.home_gait_enabled
    assert scene.sim_config.sim_camera_enable and scene.sim_config.sim_observer_camera_enable
    with pytest.raises(ValueError, match="mirror"):
        exhibition_scene(scene, replace(role, mirror_robot_id="wrong-robot"))
