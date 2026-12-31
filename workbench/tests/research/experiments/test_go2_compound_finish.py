"""Offline contracts only. End-to-end landing still requires a simulated trial."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from elesim_sim.robot.go2.home_gait.equations import LEG_ORDER, STAND_Q
from workbench.research.experiments.go2_compound_finish import LoadedFinish


def sample():
    root = Path(__file__).resolve().parents[4]
    path = root / 'payload/runtime/docker/sim/app/elesim_sim/robot/go2/home_gait/loaded_stand.npz'
    with np.load(path) as source:
        ref = dict(source)
    rpy = np.r_[ref['rpy'][:2], 2.92][None]
    rot = Rotation.from_euler('xyz', rpy).inv()
    pos = np.array([[1., -2., ref['body'][2]]])
    feet = pos+rot.inv().apply(ref['feet'])
    s = SimpleNamespace(q=ref['joints'][None], dq=np.zeros((1,12)), pos=pos, feet=feet[None],
                        rpy=rpy, rot=rot, world_velocity=np.zeros((1,3)), omega=np.zeros((1,3)),
                        loads=np.array([[60., 60., 35., 35.]]))
    return s, LoadedFinish(ref, STAND_Q[LEG_ORDER])


def test_handoff_waits_for_support_and_matches_torque_in_motor_order():
    s, finish = sample()
    s.dq[0] = np.arange(12)*.1
    tau = np.arange(12)*.3-2.
    s.loads[0, [0,3]] = 0.
    assert finish.command(s, tau) is None
    s.loads[0, 0] = 7.
    goal = finish.command(s, tau)
    np.testing.assert_allclose(90.*(goal-s.q[0, LEG_ORDER])-6.*s.dq[0, LEG_ORDER],
                               tau[LEG_ORDER], atol=1.e-12)
    np.testing.assert_allclose(finish.targets, s.feet[0], atol=1.e-12)


def test_wait_for_two_real_load_readings_before_another_foot():
    s, finish = sample()
    s.loads[0, 3] = 0.
    for _ in range(30):
        finish.command(s, np.zeros(12))
    assert finish.leg == 3 and not finish.done
    for pressure in [35., 0., 8.]:
        s.loads[0, 3] = pressure
        finish.command(s, np.zeros(12))
        assert finish.leg == 3
    finish.command(s, np.zeros(12))
    assert finish.done == [3]
    assert finish.leg == 0


def test_reaches_preparation_goal_and_flags_subsequent_unloading():
    s, finish = sample()
    for _ in range(96):
        goal = finish.command(s, np.zeros(12))
        assert np.isfinite(goal).all()
    assert sorted(finish.done) == [0,1,2,3]
    assert finish.phase == 'hold' and not finish.fault
    np.testing.assert_array_equal(goal, STAND_Q[LEG_ORDER])
    s.loads[0,1] = 0.
    finish.command(s, np.zeros(12))
    assert finish.fault == 'unloaded_stand'


def test_skewed_footprint_removes_long_support_span_after_catch():
    s, finish = sample()
    s.feet[0, 1, 0] -= .135
    s.loads[0, 3] = 0.
    for _ in range(20):
        finish.command(s, np.zeros(12))
    assert finish.leg == 3
    s.loads[0, 3] = 30.
    for _ in range(2):
        finish.command(s, np.zeros(12))
    assert finish.done == [3] and finish.leg == 1


def test_floor_relative_touchdown_survives_tilt_and_decays_before_hold():
    s, finish = sample()
    finish.command(s, np.zeros(12))
    finish.age = 60
    finish.done = [0, 1, 3]
    finish.leg = 2
    finish.step = finish.swing_ticks
    finish.lift = s.feet[0, 2].copy()
    s.loads[0, 2] = 0.
    s.rpy[0, :2] = np.deg2rad([5., 4.])
    s.rot = Rotation.from_euler('xyz', s.rpy).inv()
    goal = finish.command(s, np.zeros(12))
    # The airborne left hind toe needs more extension than in level Stand.
    assert goal[8] > STAND_Q[LEG_ORDER][8]+.04
    np.testing.assert_array_equal(finish.floor_weight, [0., 0., 1., 0.])
    s.loads[0, 2] = 35.
    for _ in range(2):
        finish.command(s, np.zeros(12))
    assert finish.phase == 'settle'
    for _ in range(6):
        finish.command(s, np.zeros(12))
    assert finish.phase == 'settle'  # Loads alone do not imply a quiet trunk.
    s.rpy[0, :2] = finish.level[:2]
    s.rot = Rotation.from_euler('xyz', s.rpy).inv()
    for _ in range(4):
        goal = finish.command(s, np.zeros(12))
    np.testing.assert_array_equal(goal, STAND_Q[LEG_ORDER])
    assert finish.phase == 'hold'


def test_forward_capture_follows_heading_and_shortens_forefoot_swing():
    s, finish = sample()
    yaw = s.rpy[0, 2]
    direction = np.array([np.cos(yaw), np.sin(yaw)])
    s.world_velocity[0, :2] = .24*direction
    s.loads[0, 0] = 0.
    for _ in range(6):
        finish.command(s, np.zeros(12))
    np.testing.assert_allclose(finish.center[:2]-s.pos[0, :2],
                               direction*(.08*.24+.14*np.sqrt(s.pos[0, 2]/9.81)))
    assert finish.leg == 0 and finish.swing_ticks == 10
