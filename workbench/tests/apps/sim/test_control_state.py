from __future__ import annotations

import pytest
from pathlib import Path

from elesim_protocol import SimMappingConfig, SimQ
from elesim_sim.control_state import SimulationStateSource
from elesim_sim.simulation.mock_objects import MockObjectCatalog
from elesim_sim.simulation.mock_object_state import MockObjectState


REPO_ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "payload").is_dir())
MOCK_OBJECTS = REPO_ROOT / "payload" / "data" / "models" / "objects"


def test_canonical_target_updates_all_sim_command_state() -> None:
    state = SimulationStateSource(SimMappingConfig())
    state.apply_target(
        {
            "command": "target",
            "q": [-0.1, 0.2, 0.3, -0.3],
            "target": [0.8, 0.0, 0.2],
            "target_dir": [1.0, 0.0, 0.0],
            "go2_vel": [0.2, -0.1, 0.3],
            "claw_closed": True,
        }
    )

    assert state.estimate_q() == SimQ(-0.1, 0.2, 0.3, -0.3)
    assert tuple(state.ik_target_xyz()) == (0.8, 0.0, 0.2)
    assert tuple(state.ik_target_dir()) == (1.0, 0.0, 0.0)
    assert state.go2_vel() == (0.2, -0.1, 0.3)
    assert state.claw_closed() is True


def test_legacy_u_is_rejected_at_sim_boundary() -> None:
    state = SimulationStateSource(SimMappingConfig())
    with pytest.raises(ValueError, match="legacy u"):
        state.apply_target({"command": "target", "u": {"linear": 20.0}})


def test_go2_posture_clears_an_older_velocity_target() -> None:
    state = SimulationStateSource(SimMappingConfig())
    state.apply_target({"command": "target", "go2_vel": [0.2, 0.0, 0.0]})
    state.apply_target({"command": "target", "go2_sport_pose": "stand_down"})

    assert state.go2_vel() == (0.0, 0.0, 0.0)
    assert state.go2_sport_pose() == "stand_down"


@pytest.mark.parametrize("bad_field", [
    {"target_dir": [1.0, 2.0]},
    {"claw_closed": "closed"},
    {"debug_markers": {}},
    {"go2_sport_pose": ""},
    {"go2_obstacles_avoid_enable": "enabled"},
])
def test_invalid_target_does_not_apply_any_part_of_the_command(bad_field) -> None:
    state = SimulationStateSource(SimMappingConfig())
    state.apply_robot_telemetry({"q": [-.12, .02, .3, -.3]})
    before = state.estimate_q()
    with pytest.raises(ValueError, match=next(iter(bad_field))):
        state.apply_target(dict(command="target", q=[-.1, 0., 0., 0.],
                                go2_vel=[.2, 0., 0.], **bad_field))
    assert state.estimate_q() == before
    assert state.go2_vel() == (0., 0., 0.)
    assert state.robot_mirror_active


def test_lease_revocation_stops_mobile_base_without_resetting_arm() -> None:
    state = SimulationStateSource(SimMappingConfig())
    state.apply_target({"command": "target", "q": [-0.1, 0.2, 0.3, -0.3], "go2_vel": [0.2, 0.0, 0.0]})
    state.revoke_control()

    assert state.go2_vel() == (0.0, 0.0, 0.0)
    assert state.estimate_q() == SimQ(-0.1, 0.2, 0.3, -0.3)


def test_sim_reset_atomically_stops_mobile_base_before_reset_is_applied() -> None:
    state = SimulationStateSource(SimMappingConfig())
    state.apply_target({"command": "target", "go2_vel": [0.2, -0.1, 0.3]})

    assert state.apply_command({"command": "sim_reset"}) == "sim_reset"

    assert state.sim_reset_seq() == 1
    assert state.go2_vel() == (0.0, 0.0, 0.0)


def test_mirroring_discards_old_sim_motion_before_returning_to_local_control() -> None:
    state = SimulationStateSource(SimMappingConfig())
    state.apply_target({"command": "target", "go2_vel": [0.2, -0.1, 0.3]})
    state.apply_robot_telemetry({"q": [-.12, 0., .3, -.3]})
    state.seed_estimate_q(state.estimate_q())
    assert state.go2_vel() == (0., 0., 0.)


def test_mock_hug_waypoint_is_identity_checked_before_q_is_applied() -> None:
    mock = MockObjectState(
        MockObjectCatalog(MOCK_OBJECTS)
    )
    spawned = mock.spawn("demo_box", (0.5, 0.0, 0.4), (0.0, 0.0, 0.0))
    state = SimulationStateSource(SimMappingConfig(), mock_object_state=mock)
    q = [-0.1, 0.2, 0.3, 0.3]
    state.apply_target(
        {
            "command": "target",
            "q": q,
            "mock_hug": {
                "solution_id": "solution-1",
                "object_revision": spawned["revision"],
                "object_sha256": spawned["sha256"],
                "final_q": q,
            },
        }
    )
    assert state.estimate_q().linear_m == q[0]
    assert mock.snapshot()["solution_id"] == "solution-1"

    state.revoke_control()
    assert mock.snapshot()["state"] == "error"
    assert mock.snapshot()["reason"] == "motion lease revoked"


@pytest.mark.parametrize("stale,reason", [
    ("revision", "stale mock object revision"), ("digest", "sha256 does not match"),
])
def test_stale_mock_hug_waypoint_cannot_move_the_arm(stale, reason) -> None:
    mock = MockObjectState(
        MockObjectCatalog(MOCK_OBJECTS)
    )
    spawned = mock.spawn("demo_box", (0.5, 0.0, 0.4), (0.0, 0.0, 0.0))
    state = SimulationStateSource(SimMappingConfig(), mock_object_state=mock)
    before = state.estimate_q()
    q = [-0.1, 0.0, 0.2, 0.2]
    with pytest.raises(ValueError, match=reason):
        state.apply_target(
            {
                "command": "target",
                "q": q,
                "mock_hug": {
                    "solution_id": "stale",
                    "object_revision": spawned["revision"] + int(stale == "revision"),
                    "object_sha256": "a" * 64 if stale == "digest" else spawned["sha256"],
                    "final_q": q,
                },
            }
        )
    assert state.estimate_q() == before


@pytest.mark.parametrize('fence', ['expiry', 'hold', 'estop', 'torque_off', 'sim_reset',
                                   'revoke', 'mirror', 'seed', 'scene_rebuild'])
def test_linear_velocity_is_scoped_to_one_fresh_arm_reference(fence):
    clock = [1.0]
    state = SimulationStateSource(SimMappingConfig(), clock=lambda: clock[0], linear_velocity_enabled=True)
    q = [-.1, .2, .3, -.3]
    command = dict(command='target', q=q, linear_velocity_m_s=-.005)
    with pytest.raises(ValueError, match="active simulated position actuator"):
        state.apply_target(command)
    state.apply_command({'command': 'torque_on'})
    state.apply_target(command)
    assert state.arm_reference() == (state.estimate_q(), -.005)
    if fence == 'expiry':
        clock[0] += .45
        state.apply_target(dict(command='target', go2_vel=[0,0,0]))
        clock[0] += .06
    elif fence == 'hold':
        state.apply_target(dict(command='target', q=q))
    elif fence == 'revoke':
        state.revoke_control()
    elif fence == 'mirror':
        state.apply_robot_telemetry(dict(q=q))
    elif fence == 'seed':
        state.seed_estimate_q(state.estimate_q())
    elif fence == 'scene_rebuild':
        state.hold_for_scene_rebuild(state.estimate_q())
    else:
        state.apply_command(dict(command=fence))
    assert state.arm_reference() == (state.estimate_q(), 0.0)


@pytest.mark.parametrize("direction", ["forward", "backward", "left", "right"])
def test_shift_and_brake_are_independent_of_arm_torque(direction):
    state = SimulationStateSource(SimMappingConfig(), home_gait_enabled=True)
    state.apply_target(dict(command="target", source="teleop-shift_" + direction, go2_vel=[0., 0., 0.]))
    initial = state.gait_motion()
    assert initial[1] == "shift_" + direction
    for action in ("torque_on", "torque_off"):
        state.apply_command({"command": action})
        assert state.gait_motion() == initial
    state.apply_target(dict(command="target", source="go2_teleop", go2_vel=[0., 0., 0.]))
    state.apply_command({"command": "torque_off"})
    assert state.gait_motion()[1] == "brake"
    state.apply_command({"command": "estop"})
    assert state.gait_motion()[:2] == ((0., 0., 0.), None)


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("end", ["expiry", "estop", "revoke"])
def test_manual_velocity_survives_arm_switch_but_not_stop_or_expiry(enabled, end):
    now = [0.]
    state = SimulationStateSource(SimMappingConfig(), home_gait_enabled=enabled, clock=lambda: now[0])
    velocity = (.2, 0., .1)
    state.apply_target(dict(command="target", source="go2_teleop", go2_vel=list(velocity)))
    now[0] = .4
    for action in ("torque_on", "torque_off"):
        state.apply_command({"command": action})
        assert state.go2_vel() == velocity
    if end == "expiry":
        now[0] = .51
    elif end == "estop":
        state.apply_command({"command": "estop"})
    else:
        state.revoke_control()
    assert state.go2_vel() == state.gait_motion()[0] == (0., 0., 0.)
