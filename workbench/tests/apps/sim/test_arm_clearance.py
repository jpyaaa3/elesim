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
    np.testing.assert_allclose(floor*1000, [455.7,130.86,-3.31,50.4], atol=.06)
    envelope.check([q(-91,-90), q(45,45)])


def test_reference_no_go_map(envelope):
    angles = range(-180, 181, 5)
    pairs = [(a, b) for a in angles for b in angles]
    rows = [q(a, b) for a, b in pairs]
    body, floor = np.concatenate(
        [envelope.gaps(rows[i:i+128]) for i in range(0, len(rows), 128)], axis=1
    )
    clear = (body > .020) & (floor > .020)
    assert ((body <= .020).sum(), (floor <= .020).sum(), clear.sum()) == (1953, 432, 3348)
    assert (clear & (abs(np.sum(pairs, axis=1)) > 180)).sum() == 600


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


@pytest.mark.parametrize("roll", [-2.0, 0., .74])
def test_manual_clearance_matches_batched_boxes(envelope, roll):
    rows = [q(a, b) for a, b in [(-95, 135), (90, -90), (65, 40), (45, 45)]]
    for row in rows:
        row[1] = roll
    body, floor = envelope.gaps(rows)
    for i, row in enumerate(rows):
        single_body, single_floor = envelope.gaps([row])
        np.testing.assert_array_equal(single_body, body[i:i+1])
        np.testing.assert_array_equal(single_floor, floor[i:i+1])


@pytest.mark.parametrize("distance, count", [(0., 1), (.004, 1), (.004001, 2), (.012, 3)])
def test_manual_interpolation_includes_exact_endpoint(envelope, monkeypatch, distance, count):
    samples = []
    monkeypatch.setattr(envelope, "check", samples.extend)
    target = [distance, 0., 0., 0.]
    envelope.check_target(SimQ(0., 0., 0., 0.), target)
    np.testing.assert_array_equal(samples, np.linspace(np.zeros(4), target, count + 1)[1:])


def test_manual_single_sample_still_blocks_collision(envelope):
    target = q(90, -90)
    with pytest.raises(ValueError, match="blocked near Go2 body"):
        envelope.check_target(SimQ(*target), target)


def test_floor_plane_matches_wxyz_rotation_and_owns_sample():
    from scipy.spatial.transform import Rotation

    clearance = ArmClearance.__new__(ArmClearance)
    rng = np.random.default_rng(57)
    for _ in range(128):
        quaternion = rng.normal(size=8)[::2]
        position = rng.normal(size=3)
        expected = Rotation.from_quat(np.roll(quaternion, -1)).as_matrix()[2]
        height = position[2]
        clearance.update_base(position, quaternion)
        position.fill(0.)
        quaternion.fill(0.)
        assert clearance.floor_plane[0] == height
        np.testing.assert_array_equal(clearance.floor_plane[1], expected)
    prior = clearance.floor_plane
    with pytest.raises(ValueError):
        clearance.update_base([0., 0., .32], np.zeros(4))
    assert clearance.floor_plane is prior


def test_single_pose_matches_vector_path_on_tilted_floor(envelope, monkeypatch):
    rng = np.random.default_rng(904)
    poses = rng.uniform([-.13, -3., -.67, -.67], [.13, 3., .67, .67], size=(256, 4))
    plane = (.27, np.array([.36, -.48, .8]))
    expected = np.stack(envelope.gaps(poses, plane=plane), axis=1)
    for backend in (envelope._distances, None):
        monkeypatch.setattr(envelope, "_distances", backend)
        actual = np.array([[gap.item() for gap in envelope.gaps([pose], plane=plane)] for pose in poses])
        assert expected.tobytes() == actual.tobytes()


def test_single_pose_keeps_floor_limit_and_rejects_invalid_plane(envelope, monkeypatch):
    pose = q(-95, 135)
    up = np.array([0., 0., 1.])
    _, floor = envelope.gaps([pose, pose], plane=(0., up))
    boundary = .020 - floor[0]
    for height in (boundary - 1e-10, boundary, boundary + 1e-10, np.nan):
        monkeypatch.setattr(envelope, "floor_plane", (height, up))
        reference = envelope.gaps([pose, pose])[1][0]
        if not np.isfinite(reference) or reference <= .020:
            with pytest.raises(ValueError, match="blocked near floor"):
                envelope.check([pose])
        else:
            envelope.check([pose])
