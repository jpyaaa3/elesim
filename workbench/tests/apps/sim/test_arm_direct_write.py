"""Direct arm writes finish with one coherent position/velocity FK update."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from elesim_sim.config import JointLimit, SimParam
from elesim_sim.runtime import SimMover


class _Entity:
    def __init__(self, claws: int, *, contiguous: bool = False) -> None:
        # Deliberate gaps model a merged floating GO2 and prevent a whole-entity
        # zero or a contiguous arm-range assumption from passing unnoticed.
        self.joints = {
            "linear": 18,
            "roll": 20,
            "bend_a": 22,
            "bend_b": 24,
        }
        if claws >= 1:
            self.joints["j_gripper_base_claw_left"] = 26
        if claws >= 2:
            self.joints["j_gripper_base_claw_right"] = 28
        if contiguous:
            self.joints = {name: 18 + i for i, name in enumerate(self.joints)}
        self.q = np.zeros(31)
        self.dq = np.arange(1.0, 32.0)
        self.links_q = self.q.copy()
        self.links_dq = self.dq.copy()
        self.calls: list[tuple] = []
        self.forward_count = 0

    def get_dofs_limit(self, *, dofs_idx_local):
        return np.full(len(dofs_idx_local), -2.), np.full(len(dofs_idx_local), 2.)

    def get_joint(self, name):
        return SimpleNamespace(dofs_idx_local=self.joints[name])

    def get_dofs_position(self, *, dofs_idx_local):
        return self.q[dofs_idx_local].copy()

    def set_dofs_position(self, values, *, dofs_idx_local, zero_velocity=True):
        self.calls.append(("position", tuple(dofs_idx_local), zero_velocity))
        self.q[dofs_idx_local] = values
        if zero_velocity:
            self.dq[:] = 0.0
        # Genesis 1.4.1 position FK refreshes both Cartesian pose and velocity.
        self.links_q = self.q.copy()
        self.links_dq = self.dq.copy()
        self.forward_count += 1

    def set_dofs_velocity(self, values, *, dofs_idx_local, skip_forward=False):
        self.calls.append(("velocity", tuple(dofs_idx_local), skip_forward))
        self.dq[dofs_idx_local] = values
        if not skip_forward:
            self.links_dq = self.dq.copy()
            self.forward_count += 1


@pytest.mark.parametrize("claws", (0, 1, 2))
@pytest.mark.parametrize("instant", (False, True))
@pytest.mark.parametrize("contiguous", (False, True))
def test_arm_and_claws_share_one_final_fk_without_clearing_go2_velocity(claws, instant, contiguous):
    entity = _Entity(claws, contiguous=contiguous)
    mover = SimMover(
        entity,
        SimParam(dt=0.01),
        JointLimit(-90.0, 90.0, 90.0),
        2,
        n_seg=1,
        linear_joint_name="linear",
        roll_joint_name="roll",
        bend_joint_names=["bend_a", "bend_b"],
    )
    entity.calls.clear()
    entity.forward_count = 0
    before_dq = entity.dq.copy()
    mover.set_claw_closed(True)
    command = mover.set_4dof_instant if instant else mover.control_4dof
    command(-0.1, 0.2, 0.3, -0.3)

    indices = list(entity.joints.values())
    assert entity.calls == [
        ("velocity", tuple(indices), True),
        ("position", tuple(indices), False),
    ]
    assert entity.forward_count == 1
    expected_dq = before_dq.copy()
    expected_dq[indices] = 0.0
    np.testing.assert_array_equal(entity.dq, expected_dq)
    np.testing.assert_array_equal(entity.links_dq, expected_dq)
    np.testing.assert_array_equal(entity.links_q, entity.q)
    np.testing.assert_array_equal(entity.q[indices[:4]], mover.get_last_command_full())
    if claws:
        assert entity.q[indices[4]] < 0.0
    if claws == 2:
        assert entity.q[indices[5]] > 0.0


def test_large_command_advances_by_each_axis_limit_per_sim_step():
    entity = _Entity(0)
    entity.joints["linear"], entity.joints["bend_b"] = 24, 18
    params = SimParam(dt=.01, profile_vel_seg2=30)
    mover = SimMover(entity, params, JointLimit(-90., 90., 90.), 2, n_seg=1,
                     linear_joint_name="linear", roll_joint_name="roll",
                     bend_joint_names=["bend_a", "bend_b"])
    mover.control_4dof(-.1, .2, .3, -.3)
    actual = [entity.q[entity.joints[name]] for name in ("linear", "roll", "bend_a", "bend_b")]
    np.testing.assert_allclose(actual, np.array(mover.command_rates) * [-.01, .01, .01, -.01])


def test_new_command_after_reset_obeys_rate_limit():
    from elesim_protocol import SimMappingConfig, SimQ
    from elesim_sim.runtime import SimScene

    entity = _Entity(0)
    mover = SimMover(entity, SimParam(dt=.01), JointLimit(-90., 90., 36.), 2,
                     n_seg=1, linear_joint_name="linear", roll_joint_name="roll",
                     bend_joint_names=["bend_a", "bend_b"])
    scene = SimScene(mover=mover)
    start = scene.apply_spawn_arm_pose(SimMappingConfig(), hold_instant_frames=8)
    scene.apply_sim_q(start)
    target = SimQ(start.linear_m, start.roll_rad + .5, start.theta1_rad, start.theta2_rad)
    scene.apply_sim_q(target)
    assert entity.q[entity.joints["roll"]] == pytest.approx(start.roll_rad + .01 * mover.command_rates[1])
    assert scene._force_instant_arm_frames == 0

def test_ideal_control_locks_only_arm_dofs_at_each_new_command():
    from unittest.mock import Mock

    entity = _Entity(2)
    entity.set_dofs_limit = Mock()
    mover = SimMover(entity, SimParam(dt=.01), JointLimit(-90., 90., 90.), 2, n_seg=1,
                     linear_joint_name="linear", roll_joint_name="roll",
                     bend_joint_names=["bend_a", "bend_b"], control_mode="ideal")
    for target in ((-.12, 0., -.5, .5), (-.02, .8, .3, -.2)):
        mover.control_4dof(*target)
        lower, upper = entity.set_dofs_limit.call_args.args
        np.testing.assert_allclose(lower, target)
        np.testing.assert_equal(upper, lower)
        assert entity.set_dofs_limit.call_args.kwargs["dofs_idx_local"] == mover.dofs_idx_local
        entity.q[mover.dofs_idx_local] += .003
        mover.reapply_last_kinematic_pose()
        np.testing.assert_allclose(mover.get_dofs_position(), target)
        mover.control_4dof(*target)
    assert entity.set_dofs_limit.call_count == 2

@pytest.mark.parametrize("claws, contiguous", [(0, False), (1, True), (2, False)])
def test_moving_ideal_arm_supplies_four_start_poses_and_velocities_to_one_physics_step(claws, contiguous):
    entity = _Entity(claws, contiguous=contiguous)
    bounds = []

    def set_limit(lower, upper, *, dofs_idx_local):
        assert list(dofs_idx_local) == list(entity.joints.values())[:4]
        bounds.append((np.array(lower), np.array(upper)))

    entity.set_dofs_limit = set_limit
    mover = SimMover(entity, SimParam(dt=.01), JointLimit(-90., 90., 90.), 2, n_seg=1,
                     linear_joint_name="linear", roll_joint_name="roll",
                     bend_joint_names=["bend_a", "bend_b"], control_mode="ideal")
    start = mover.set_4dof_instant(-.12, 0., .1, -.1)
    mover.control_4dof(-.1, .01, .11, -.11)  # Superseded before the next tick.
    end = mover.control_4dof(-.11, .02, .14, -.12)
    bounds.clear()
    samples = []
    expected_claws = entity.q[list(entity.joints.values())[4:]].copy()
    def solve(i):
        np.testing.assert_array_equal(entity.q[list(entity.joints.values())[4:]], expected_claws)
        samples.append((mover.get_dofs_position(), entity.dq[mover.dofs_idx_local].copy()))
    rigid = SimpleNamespace(substep=solve)
    sim = SimpleNamespace(substeps=4, substep_dt=.0025, rigid_solver=rigid,
                          _rigid_only=True, _requires_grad=False)
    def step():
        for i in range(4):
            rigid.substep(i)
    mover.step_moving_ideal_arm(SimpleNamespace(sim=sim, step=step), {})
    assert rigid.substep is solve
    assert len(samples) == 4
    assert len(bounds) == 5
    np.testing.assert_allclose(bounds[-1], [end, end])
    for i, (q, dq) in enumerate(samples):
        p0, p1 = start+i*(end-start)/4, start+(i+1)*(end-start)/4
        np.testing.assert_allclose(bounds[i], [np.minimum(p0, p1), np.maximum(p0, p1)])
        np.testing.assert_allclose(q, start + i*(end-start)/4)
        np.testing.assert_allclose(dq, (end-start)/.01)
    mover.reapply_last_kinematic_pose()
    np.testing.assert_allclose(mover.get_dofs_position(), end)
    mover.control_4dof(*end)
    assert mover._ideal_step_start is None

def test_hug_switch_restores_model_limits_and_retains_individual_unloaded_joint_positions():
    from unittest.mock import Mock
    entity = _Entity(0)
    for name in ("set_dofs_limit", "set_dofs_kp", "set_dofs_kv", "set_dofs_force_range",
                 "control_dofs_force", "control_dofs_position"):
        setattr(entity, name, Mock())
    mover = SimMover(entity, SimParam(dt=.01), JointLimit(-90., 90., 90.), 2, n_seg=2,
                     linear_joint_name="linear", roll_joint_name="roll",
                     bend_joint_names=["bend_a", "bend_b"], control_mode="ideal")
    pose = (-.1, 0., -.2, 0.)
    mover.set_4dof_instant(*pose)
    mover.begin_hug()
    np.testing.assert_equal(entity.set_dofs_limit.call_args.args, np.array([[-2.]*4, [2.]*4]))
    mover.control_4dof(*pose)
    mover.control_4dof(*pose)
    assert mover.hug_servo_active
    entity.q[mover.dofs_idx_local] = [-.1, 0., -.195, -.205]
    mover.end_hug()
    mover.control_4dof(*pose)
    mover.reapply_last_kinematic_pose()
    np.testing.assert_equal(mover.get_dofs_position(), [-.1, 0., -.195, -.205])
    assert mover.control_mode == "ideal"

@pytest.mark.parametrize("other,force,speed,expected", [
    (0, 1., 0., True), (0, 0., 0., False), (0, 1., .02, False),
    (8, 1., 0., False), (3, 1., 0., False),
    (0, 1., .001, True), (0, 1., .0011, False),
])
def test_hug_release_requires_loaded_floor_clear_robot_and_stationary_arm(other, force, speed, expected):
    entity = _Entity(0)
    mover = SimMover(entity, SimParam(dt=.01), JointLimit(-90.,90.,90.), 2, n_seg=1,
                     linear_joint_name="linear", roll_joint_name="roll", bend_joint_names=["bend_a","bend_b"])
    mover._last_q_target = mover.get_last_command_full()
    entity.links = [SimpleNamespace(idx=8)]
    entity.get_dofs_velocity = lambda **_: np.array([speed,0.,0.,0.])
    # The robot contact veto must hold even with a separately loaded floor.
    floor_force = 1. if other == 8 else 0.
    obj = SimpleNamespace(get_contacts=lambda **_: dict(valid_mask=[True, True],
        link_a=[10,10], link_b=[other,0], force_a=[[0.,0.,force],[0.,0.,floor_force]]))
    assert mover.released_on_floor(obj,(0,)) == expected


@pytest.mark.parametrize("roll_error, position_writes", [(0., 1), (.002, 2)])
def test_timed_ideal_sweep_preserves_foot_contacts_until_joint_correction(roll_error, position_writes):
    entity = _Entity(0, contiguous=True)
    entity.set_dofs_limit = lambda *args, **kwargs: None
    mover = SimMover(entity, SimParam(dt=.01), JointLimit(-90., 90., 90.), 2, n_seg=1,
                     linear_joint_name="linear", roll_joint_name="roll",
                     bend_joint_names=["bend_a", "bend_b"], control_mode="ideal")
    start = mover.set_4dof_instant(-.12, 0., .1, -.1)
    end = mover.control_4dof(-.1199, .001, .1005, -.1005, timed_velocity=(0.,)*4)
    indices = mover.dofs_idx_local
    def solve(i):
        np.testing.assert_allclose(entity.q[indices], start + (end-start)*i/4, atol=1e-7)
        entity.q[indices] += entity.dq[indices] * .0025
        if i == 1:
            entity.q[indices[1]] += roll_error
    solver = SimpleNamespace(substep=solve)
    sim = SimpleNamespace(substeps=4, substep_dt=.0025, rigid_solver=solver,
                          _rigid_only=True, _requires_grad=False)
    def step():
        for i in range(4):
            solver.substep(i)
    entity.calls.clear()
    mover.step_moving_ideal_arm(SimpleNamespace(sim=sim, step=step), {})
    assert sum(op == "position" for op, *_ in entity.calls) == position_writes
    np.testing.assert_allclose(entity.q[indices], end)


def test_restored_ideal_pose_skips_only_one_identical_pre_step_write():
    entity = _Entity(2)
    entity.set_dofs_limit = lambda *args, **kwargs: None
    mover = SimMover(entity, SimParam(dt=.01), JointLimit(-90., 90., 90.), 2, n_seg=1,
                     linear_joint_name="linear", roll_joint_name="roll",
                     bend_joint_names=["bend_a", "bend_b"], control_mode="ideal")
    home = (-.12, 0., -.5, .5)
    mover.set_4dof_instant(*home)
    mover.reapply_last_kinematic_pose()
    entity.calls.clear()
    mover.control_4dof(*home)
    assert entity.calls == []
    mover.control_4dof(*home)
    assert len(entity.calls) == 2
    mover.reapply_last_kinematic_pose()
    mover.set_claw_closed(True)
    mover.control_4dof(*home)
    assert entity.q[entity.joints["j_gripper_base_claw_left"]] < 0.
    mover.reapply_last_kinematic_pose()
    mover.control_4dof(-.11, *home[1:])
    assert entity.q[entity.joints["linear"]] == -.11


def test_prescribed_home_releases_before_changed_reference_and_hug():
    entity = _Entity(2)
    entity.supports_stationary_dofs = True
    entity.set_dofs_limit = lambda *args, **kwargs: None
    entity.prescribe_stationary_dofs = lambda values, indices: entity.calls.append(("hold", tuple(indices)))
    entity.control_dofs_force = lambda force, dofs_idx_local: entity.calls.append(("release", tuple(dofs_idx_local)))
    mover = SimMover(entity, SimParam(dt=.01), JointLimit(-90., 90., 90.), 2, n_seg=1,
                     linear_joint_name="linear", roll_joint_name="roll",
                     bend_joint_names=["bend_a", "bend_b"], control_mode="ideal")
    home = (-.12, 0., -.5, .5)
    mover.set_4dof_instant(*home)
    mover.reapply_last_kinematic_pose()
    entity.calls.clear()
    for _ in range(3):
        mover.control_4dof(*home)
        mover.reapply_last_kinematic_pose()
    assert entity.calls == [("hold", tuple(entity.joints.values()))]
    mover.control_4dof(-.11, *home[1:])
    assert [event[0] for event in entity.calls] == ["hold", "release", "velocity", "position"]
    mover.reapply_last_kinematic_pose()
    mover.control_4dof(-.11, *home[1:])
    from unittest.mock import Mock
    mover._configure_actuator = lambda: setattr(mover, "_actuator", Mock())
    mover.begin_hug()
    assert entity.calls[-1] == ("release", tuple(entity.joints.values()))
    assert mover.hug_servo_active


@pytest.mark.parametrize('fail', [False, True])
def test_prescribed_native_tick_stages_sweeps_once_and_restores_limits(fail):
    entity = _Entity(0, contiguous=True)
    entity._dof_start = 3
    limits = []
    entity.set_dofs_limit = lambda lo, hi, **kw: limits.append((np.copy(lo), np.copy(hi)))
    mover = SimMover(entity, SimParam(dt=.01), JointLimit(-90., 90., 90.), 2, n_seg=1,
                     linear_joint_name='linear', roll_joint_name='roll',
                     bend_joint_names=['bend_a', 'bend_b'], control_mode='ideal')
    start = mover.set_4dof_instant(-.12, 0., .1, -.1).copy()
    end = mover.control_4dof(-.1199, .001, .1005, -.1005, timed_velocity=(0.,)*4)
    mover._direct_zero_velocity = SimpleNamespace(is_cuda=True)
    calls = []

    class Solver:
        n_envs = 0
        _enable_collision = True
        _disable_constraint = _enable_mujoco_compatibility = False

        def substep(self, frame):
            pytest.fail("the runtime must not run its own loop")

        def stage_prescribed(self, packet, first, width, timed, roll):
            assert (first, width, timed, roll) == (21, 4, True, 1)
            p = np.linspace(start, end, 5)
            np.testing.assert_allclose(packet[:4], p[:-1])
            np.testing.assert_allclose(packet[4:8], np.minimum(p[:-1], p[1:]))
            np.testing.assert_allclose(packet[8:12], np.maximum(p[:-1], p[1:]))
            np.testing.assert_allclose(packet[12], (end - start) / .01)
            np.testing.assert_array_equal(packet[13], end)
            calls.append("stage")
            return True

        def finish_prescribed(self):
            calls.append("finish")
            return end

    def step():
        calls.append("step")
        if fail:
            raise RuntimeError("failed solve")

    sim = SimpleNamespace(substeps=4, substep_dt=.0025, rigid_solver=Solver(),
                          _rigid_only=True, _requires_grad=False)
    scene = SimpleNamespace(sim=sim, step=step)
    mover._apply_all_direct = lambda q: calls.append("restore")
    if fail:
        with pytest.raises(RuntimeError, match="failed solve"):
            mover.step_moving_ideal_arm(scene, {})
    else:
        mover.step_moving_ideal_arm(scene, {})
    assert calls == ["stage", "step"] + (["restore"] if fail else []) + ["finish"]
    assert mover._ideal_step_start is None
    np.testing.assert_array_equal(limits[-1], (end, end))
