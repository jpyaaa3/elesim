from pathlib import Path
import numpy as np
import pytest

from elesim_protocol import SimMappingConfig, SimQ
from elesim_sim.config.schema import SpawnConfig
from elesim_sim.control_state import SimulationStateSource
from elesim_sim.simulation.arm_clearance import ArmClearance


@pytest.fixture(scope="module")
def envelope():
    model = Path(__file__).resolve().parents[4] / "payload/data/models/planning/zed-mini"
    return ArmClearance(model, SpawnConfig(go2_spawn_height=.32),
                        assembly=model.parents[1] / "assemblies/zed-mini")


def q(a, b):
    return [-.1065, 0., float(np.deg2rad(a/5)), float(np.deg2rad(b/5))]


def test_model_distances_and_no_total_angle_cutoff(envelope):
    body, floor = envelope.gaps([q(-95,135), q(90,-90), q(65,40), q(45,45)])
    np.testing.assert_allclose(body*1000, [80.7,-8.6,24.5,49.3], atol=.06)
    np.testing.assert_allclose(floor*1000, [455.7,138.3,-8.7,50.4], atol=.06)
    envelope.check([q(-91,-90), q(45,45)])


def test_reference_no_go_map(envelope):
    angles = range(-180, 181, 5)
    pairs = [(a, b) for a in angles for b in angles]
    rows = [q(a, b) for a, b in pairs]
    body, floor = np.concatenate(
        [envelope.gaps(rows[i:i+128]) for i in range(0, len(rows), 128)], axis=1
    )
    clear = (body > .020) & (floor > .020)
    assert ((body <= .020).sum(), (floor <= .020).sum(), clear.sum()) == (1928, 429, 3369)
    assert (clear & (abs(np.sum(pairs, axis=1)) > 180)).sum() == 614


@pytest.mark.parametrize("operation", ["start", "start_home"])
def test_timed_path_stops_when_base_lowers(envelope, operation):
    state = SimulationStateSource(SimMappingConfig(), arm_clearance=envelope)
    state.set_physics_profile(dict(arm_control_mode="position"))
    state.apply_command(dict(command="torque_on"))
    initial = SimQ(*q(45, 45))
    state.seed_estimate_q(initial)
    state.apply_target(dict(command="target", timed_arm=dict(
        id="lower", operation=operation, dt_s=.01, q=[q(45, 45), q(45, 45)])))
    state.advance_sim_time(0., initial, .01)
    assert state.timed_arm_active()
    try:
        envelope.update_base([1., 2., .16], [1., 0., 0., 0.])
        state.advance_sim_time(.01, initial, .01)
        assert state.timed_arm_status()["reason"] == "arm_clearance"
        assert state.estimate_q() == initial
    finally:
        envelope.update_base([0., 0., .32], [1., 0., 0., 0.])


def test_home_only_moves_arm(envelope):
    state = SimulationStateSource(SimMappingConfig(), arm_clearance=envelope)
    state.set_physics_profile(dict(arm_control_mode="position"))
    state.apply_command(dict(command="torque_on"))
    home = [-.12, 0., -np.deg2rad(34), np.deg2rad(34)]
    path = np.linspace(q(-95, 135), home, 121).tolist()
    state.seed_estimate_q(SimQ(*path[0]))
    state.apply_target(dict(command="target", timed_arm=dict(
        id="home", operation="start_home", dt_s=.01, q=path)))
    for i in range(len(path)):
        state.advance_sim_time(i*.01, state.estimate_q(), .01)
        assert state.sim_reset_seq() == state.go2_sport_pose_seq() == 0
        assert state.go2_vel() == (0., 0., 0.)
    assert state.estimate_q() == SimQ(*home)


def test_reject_before_mutating_arm_or_other_commands(envelope):
    state = SimulationStateSource(SimMappingConfig(command_direction=(1,1,1,-1)), arm_clearance=envelope)
    state.apply_target(dict(command="target", q=q(-95,135)))
    state.apply_target(dict(command="target", q=q(0,0)))
    before = state.estimate_q()
    for target in (q(90,-90), q(65,40)):
        with pytest.raises(ValueError, match="Sim arm blocked"):
            state.apply_target(dict(command="target", q=target, go2_vel=[.1,0.,0.]))
        assert state.estimate_q() == before
        assert state.go2_vel() == (0.,0.,0.)
    state._physics_profile = {"arm_control_mode": "position"}
    state.apply_command({"command": "torque_on"})
    with pytest.raises(ValueError, match="floor"):
        state._accept_timed(dict(id="test", operation="start", dt_s=.01, q=[q(0,0),q(65,40),q(0,0)]))
    assert not state.timed_arm_active() and state.estimate_q() == before


def test_reject_intermediate_collision_between_clear_endpoints(envelope):
    start, end = q(65,40), q(65,40)
    start[1], end[1] = -1.57, 1.57
    envelope.check([start, end])
    with pytest.raises(ValueError, match="Sim arm blocked"):
        envelope.check_target(SimQ(*start), end)


def test_floor_uses_updated_body_pose(envelope):
    try:
        envelope.update_base([5., -2., .16], [1., 0., 0., 0.])
        with pytest.raises(ValueError, match="floor"):
            envelope.check([q(45,45)])
    finally:
        envelope.update_base([0., 0., .32], [1., 0., 0., 0.])


def test_wide_hug_paths_clear_body_and_floor(envelope):
    root=Path(__file__).resolve().parents[4]/'payload/data/policies/hug-wide'
    for d in range(50,201,5):
        if d==100:
            continue
        with np.load(root/f'd{d}.npz',allow_pickle=False) as data:
            for path in data['commands']:
                state = SimulationStateSource(SimMappingConfig(), arm_clearance=envelope)
                state.set_physics_profile(dict(arm_control_mode='ideal'))
                state.apply_command(dict(command='torque_on'))
                state.seed_estimate_q(SimQ(*path[0]))
                state.apply_target(dict(command='target', timed_arm=dict(
                    id=f'd{d}',operation='start_hug',dt_s=.01,q=path.tolist())))
                assert state.timed_arm_active()
