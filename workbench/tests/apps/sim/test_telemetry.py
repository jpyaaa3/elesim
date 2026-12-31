from __future__ import annotations

import numpy as np

from elesim_protocol import SimQ
from elesim_sim.telemetry import RuntimeTelemetry


def test_go2_controller_fault_is_published_and_empty_reset_clears_it():
    from types import SimpleNamespace
    emitted = []
    base = SimpleNamespace(get_pos=lambda:np.array([0.,0.,.3]),
        get_quat=lambda:np.array([1.,0.,0.,0.]),get_vel=lambda:np.zeros(3),get_ang=lambda:np.zeros(3))
    entity = SimpleNamespace(get_link=lambda _name:base)
    telemetry = RuntimeTelemetry(emitted.append)
    telemetry.send_go2_base(entity, go2_controller_fault='touchdown timeout')
    assert emitted[-1]['go2_controller_fault'] == 'touchdown timeout'
    telemetry.send_go2_base(entity, go2_controller_fault='')
    assert emitted[-1]['go2_controller_fault'] == ''


def test_leg_transition_stage_is_paired_with_the_measured_body():
    from types import SimpleNamespace
    emitted=[]
    base=SimpleNamespace(get_pos=lambda:np.array([.2,.1,.3]),
        get_quat=lambda:np.array([1.,0.,0.,0.]),get_vel=lambda:np.zeros(3),get_ang=lambda:np.zeros(3))
    telemetry=RuntimeTelemetry(emitted.append)
    for stage in ('walk','to_stand','stand'):
        telemetry.send_go2_base(SimpleNamespace(get_link=lambda _:base),go2_locomotion_stage=stage,
                                sim_time_s=2.75)
        assert emitted[-1]['go2_locomotion_stage']==stage
        assert emitted[-1]['go2_base_sim_time_s']==2.75
        assert emitted[-1]['go2_base_pos']==[.2,.1,.3]


def test_runtime_telemetry_uses_canonical_q_and_normalized_direction() -> None:
    emitted: list[dict[str, object]] = []
    telemetry = RuntimeTelemetry(emitted.append)

    telemetry.send_actual_tip(
        np.array([0.7, 0.0, 0.2]),
        np.array([2.0, 0.0, 0.0]),
        arm_q=SimQ(-0.1, 0.2, 0.3, -0.3),
        sim_time_s=1.5,
        sim_step_count=75,
    )

    assert emitted[-1]["q"] == [-0.1, 0.2, 0.3, -0.3]
    assert emitted[-1]['q_source'] == 'simulated'
    assert emitted[-1]['measurement_time_s'] > 0
    assert emitted[-1]['measurement_monotonic_s'] > 0
    assert emitted[-1]["actual_tip"] == [0.7, 0.0, 0.2]
    assert emitted[-1]["actual_tip_dir"] == [1.0, 0.0, 0.0]
    assert emitted[-1]["sim_time_s"] == 1.5
    assert emitted[-1]["sim_step_count"] == 75


def test_atomic_step_feedback_discards_failed_partial_read():
    from types import SimpleNamespace
    import pytest
    packets = []
    telemetry = RuntimeTelemetry(packets.append)
    with pytest.raises(RuntimeError):
        with telemetry.frame() as frame:
            frame.send_actual_tip(None, arm_q=SimQ(0,0,0,0))
            raise RuntimeError('base read failed')
    with telemetry.frame() as frame:
        frame.send_actual_tip(None, arm_q=SimQ(0,0,0,0), sim_step_count=11)
        assert not packets
        snapshot = SimpleNamespace(base_fields=lambda _: (np.zeros(3), np.array([1.,0,0,0]), np.zeros(3), np.zeros(3)))
        frame.send_go2_base(None, snapshot=snapshot, sim_step_count=11)
    packet, = packets
    assert packet['measurement_time_s'] == packet['go2_base_timestamp_s']
    assert packet['sim_step_count'] == 11


def test_mounted_leg_positions_share_the_measured_pose_and_canonical_leg_order():
    from types import SimpleNamespace
    import pytest

    packets = []
    telemetry = RuntimeTelemetry(packets.append)
    base = SimpleNamespace(get_pos=lambda: np.array([0., 0., .3]),
                           get_quat=lambda: np.array([1., 0., 0., 0.]),
                           get_vel=lambda: np.zeros(3), get_ang=lambda: np.zeros(3))
    indices = list(range(17, 5, -1))
    q = np.arange(25) / 10
    entity = SimpleNamespace(get_link=lambda _: base,
                             get_dofs_position=lambda dofs_idx_local: q[dofs_idx_local])
    snapshot = SimpleNamespace(position=q.copy(), base_fields=lambda _: (
        base.get_pos(), base.get_quat(), base.get_vel(), base.get_ang()))
    for source in (None, snapshot):
        with telemetry.frame() as frame:
            frame.send_actual_tip(None, arm_q=SimQ(0, 0, 0, 0))
            frame.send_go2_base(entity, snapshot=source, leg_dof_indices=indices)
        packet = packets[-1]
        assert packet['go2_leg_q'] == q[indices].tolist()
        assert packet['go2_base_timestamp_s'] == packet['measurement_time_s']
    snapshot.position[indices[0]] = np.nan
    with pytest.raises(ValueError, match="measured Go2"):
        with telemetry.frame() as frame:
            frame.send_go2_base(entity, snapshot=snapshot, leg_dof_indices=indices)
    assert len(packets) == 2


def test_feedback_vectors_are_owned_lists_from_strided_measurements():
    xyz = np.arange(6, dtype=np.float32)[::2]
    vector = RuntimeTelemetry._vec3(xyz)
    xyz[:] = -1
    assert vector == [0., 2., 4.]
    assert all(type(component) is float for component in vector)


def test_body_velocity_rotation_preserves_both_vectors_and_rounding():
    from types import SimpleNamespace

    from scipy.spatial.transform import Rotation

    packets = []
    telemetry = RuntimeTelemetry(packets.append)
    rng = np.random.default_rng(771)
    for dtype in (np.float32, np.float64):
        for i in range(128):
            q = rng.normal(size=4).astype(dtype)
            vectors = rng.normal(size=(2, 6)).astype(dtype)[:, ::2]
            if i == 0:
                q[:] = [1., 0., 0., 0.]
                vectors[:] = np.copysign(0., vectors)
            vectors.setflags(write=False)
            snapshot = SimpleNamespace(base_fields=lambda _: (np.zeros(3), q, *vectors))
            telemetry.send_go2_base(None, snapshot=snapshot)
            packet = packets.pop()
            actual = np.array([packet["go2_base_lin_vel_body"], packet["go2_base_ang_vel"]])
            expected = Rotation.from_quat(q[[1, 2, 3, 0]].astype(float)).inv().apply(list(vectors))
            assert actual.tobytes() == expected.tobytes()


def test_incomplete_base_velocities_cannot_broadcast_into_telemetry():
    from types import SimpleNamespace

    import pytest

    emitted = []
    telemetry = RuntimeTelemetry(emitted.append)
    snapshot = SimpleNamespace(base_fields=lambda _: (
        np.zeros(3), np.array([1., 0., 0., 0.]), np.ones(1), np.ones(1)))
    with pytest.raises(ValueError):
        with telemetry.frame() as sample:
            sample.send_actual_tip(np.zeros(3))
            sample.send_go2_base(None, snapshot=snapshot)
    assert not emitted
