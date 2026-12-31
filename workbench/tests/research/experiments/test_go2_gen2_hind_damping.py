"""Checks for the optional three-contact forward braking increment."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from elesim_sim.robot.go2.home_gait.equations import LEG_ORDER
from workbench.research.analysis import go2_gen2_landing_replay as replay
from workbench.research.experiments.go2_gen2_hind_damping import allow_hind_damping, hind_damping
from workbench.research.experiments.go2_gen2_loaded_gait import transfer_class
from workbench.research.experiments.go2_repair_finish import _reaction_torque
from workbench.tests.research.experiments.test_go2_gen2_bound308 import BOUND
from workbench.tests.research.experiments.test_go2_repair_finish import setup_brake


def _entry(yaw=0.):
    s, b = setup_brake()
    b.age = 0
    b.attitude = np.array([.01, np.deg2rad(8.), yaw])
    s.rpy[0] = b.attitude
    s.rot = Rotation.from_euler("xyz", s.rpy).inv()
    world = Rotation.from_euler("z", yaw)
    s.world_velocity[0] = world.apply([.17, .02, 0.])
    s.feet[0] = s.pos[0] + world.apply(s.feet[0]-s.pos[0])
    s.loads[0] = [90., 83., 0., 15.]
    return s, b


def _swing(leg=2, yaw=0.):
    s, b = _entry(yaw)
    b.hind_damping_enabled = allow_hind_damping(b, s)
    assert b.hind_damping_enabled
    b.age, b.leg, b.step = 11, leg, 6
    s.loads[0] = [110., 45., 38., 38.]
    s.loads[0, leg] = 0.
    return s, b


def _offset(s, b):
    return hind_damping(b, s, _reaction_torque, LEG_ORDER)


@pytest.mark.parametrize("planted", [True, False])
@pytest.mark.parametrize("entry_load", [15., 65.])
def test_only_measured_planted_release_and_weak_entry_enable_damping(planted, entry_load):
    release, old = setup_brake()
    release.world_velocity[0, 0] = .8
    release.feet[0, :, 0] += [-.04, .04, .04, -.04]
    release.loads[0] = [70., 70., 20., 40.] if planted else [70., 70., 20., 0.]
    profile = dict(gen2_bearing_hind=True, gen2_planted_ticks=0)
    brakes = []
    entry, _ = _entry()
    entry.loads[0, 3] = entry_load
    for flags in (profile, dict(profile, gen2_hind_damping=True)):
        config = dict(BOUND, **replay.OPTIONS, **flags)
        b = transfer_class(config)(old.ref, old.stand, config["event_stop"])
        b.prepare_release(release, release_tick=423)
        assert b.planted_brake is planted
        b.command(entry, np.zeros(12))
        assert b.age == 0
        brakes.append(b)
    assert brakes[1].hind_damping_enabled is (planted and entry_load < 20.)
    assert not hasattr(brakes[0], "hind_damping_enabled")
    # The initial reserve has expired. The extra damping must still reach the
    # issued joint target when the unloaded hind limb is halfway to touchdown.
    entry.loads[0] = [110., 45., 0., 38.]
    goals = []
    for b in brakes:
        b.age, b.leg, b.step, b.swing_ticks = 12, 2, 6, 12
        b.lift = entry.feet[0, 2].copy()
        b.phase = "place_RL"
        goals.append(b._place(entry))
    expected = _offset(entry, brakes[1])
    np.testing.assert_allclose(goals[1]-goals[0], expected, atol=1.e-15)
    assert bool(expected.any()) == (planted and entry_load < 20.)


@pytest.mark.parametrize("options", [
    {}, dict(gen2_planted_ticks=0), dict(gen2_bearing_hind=True),
    dict(gen2_bearing_hind=True, gen2_planted_ticks=2),
    dict(gen2_bearing_hind=True, gen2_planted_ticks=0, gen2_hind_damping=1),
])
def test_damping_contract_is_identical_in_replay_and_worker(options):
    profile = {"gen2_hind_damping": True, **options}
    with pytest.raises(ValueError):
        transfer_class(dict(BOUND, **replay.OPTIONS, **profile))
    with pytest.raises(ValueError):
        replay.inputs({"case": "{}"}, profile=profile)


def _force(s, b, offset):
    # Recover the incremental ground wrench from the actual joint output.
    joints = s.q[0, LEG_ORDER].reshape(4, 3)
    matrices = np.stack([_reaction_torque(joints, np.tile(v, (4, 1))) for v in np.eye(3)], axis=2)
    local = np.linalg.solve(matrices, (b.kp*offset)[:, :, None])[:, :, 0]
    return s.rot[0].inv().apply(local)


@pytest.mark.parametrize("age,pitch,speed,loads", [
    (1, 8., .15, [90., 83., 0., 15.]), (0, 6., .15, [90., 83., 0., 15.]),
    (0, 8., .10, [90., 83., 0., 15.]), (0, 8., .15, [90., 80., 0., 30.]),
    (0, 8., .15, [90., 5., 0., 15.]), (0, 8., .15, [90., 80., 0., 5.]),
])
def test_entry_requires_weak_rear_support_and_nose_down_forward_motion(age, pitch, speed, loads):
    s, b = _entry()
    b.age, b.attitude[1], s.world_velocity[0, 0] = age, np.deg2rad(pitch), speed
    s.loads[0] = loads
    assert not allow_hind_damping(b, s)


@pytest.mark.parametrize("leg", [2, 3])
@pytest.mark.parametrize("yaw", [0., 2.7, -1.2])
def test_ground_force_is_forward_and_neutral_in_all_three_moments(leg, yaw):
    s, b = _swing(leg, yaw)
    offset = _offset(s, b)
    force = _force(s, b, offset)
    forward = np.array([np.cos(yaw), np.sin(yaw), 0.])
    np.testing.assert_allclose(force.sum(axis=0), 105.*(.17-.10)*forward, atol=1.e-12)
    np.testing.assert_allclose(np.cross(s.feet[0]-s.pos[0], force).sum(axis=0), 0., atol=1.e-12)
    np.testing.assert_array_equal(offset[leg], 0.)
    assert force[leg ^ 1, 2] > 0. and force[:2, 2].sum() < 0.


@pytest.mark.parametrize("change", [
    dict(hind_damping_enabled=False), dict(guarded=False), dict(done=[3]),
    dict(leg=None), dict(leg=1), dict(step=0), dict(step=1), dict(step=12),
    dict(step=15), dict(age=6),
])
def test_only_first_rear_swing_and_no_change_to_clock(change):
    s, b = _swing()
    vars(b).update(change)
    before = (b.age, b.step, b.swing_ticks, b.leg, b.done.copy(), b.phase)
    np.testing.assert_array_equal(_offset(s, b), 0.)
    assert before == (b.age, b.step, b.swing_ticks, b.leg, b.done, b.phase)


@pytest.mark.parametrize("loads,speed", [
    ([100., 35., 0., 14.99], .17), ([100., 5., 0., 35.], .17),
    ([100., 35., 5.01, 35.], .17), ([100., 35., 0., 35.], .10),
    ([100., 35., 0., 35.], -.2),
])
def test_no_increment_when_tripod_or_forward_speed_lost(loads, speed):
    s, b = _swing()
    s.loads[0], s.world_velocity[0, 0] = loads, speed
    np.testing.assert_array_equal(_offset(s, b), 0.)


def test_smooth_edges_and_degenerate_or_one_sided_tripod():
    s, b = _swing()
    peak = _offset(s, b)
    for step in (2, b.swing_ticks-1):
        b.step = step
        np.testing.assert_allclose(_offset(s, b), .5*peak)
    s.feet[0, 3] = s.feet[0, 0]
    np.testing.assert_array_equal(_offset(s, b), 0.)
    s.feet[0, :, 1] = s.pos[0, 1] + [.10, .05, .20, .25]
    np.testing.assert_array_equal(_offset(s, b), 0.)


def test_joint_increment_limit_scales_the_other_feet_together():
    s, b = _swing()
    s.rpy[:] = 0.
    s.rot = Rotation.from_euler("xyz", s.rpy).inv()
    s.world_velocity[0] = [.17, 0., 0.]
    original = _force(s, b, _offset(s, b))
    # Pure forward baseline has no abduction torque in this configuration.
    b.kp[3, 0] = 10.
    offset = _offset(s, b)
    limited = _force(s, b, offset)
    assert abs(offset[3, 0]) == pytest.approx(.03)
    ratio = limited[:, 0].sum()/original[:, 0].sum()
    assert 0. < ratio < 1.
    np.testing.assert_allclose(limited, ratio*original, atol=1.e-12)


@pytest.mark.parametrize("speed", [.14, .18, .23, .29, .55])
@pytest.mark.parametrize("reserve", [0., 4.])
def test_one_common_scale_preserves_moment_and_all_reserves(speed, reserve):
    s, b = _swing()
    s.world_velocity[0, 0] = speed
    b.age, b.step, b.bearing_hind, b.reserve = 7, 2, 3, reserve
    s.loads[0] = [120., 36., 0., 19.]
    offset = _offset(s, b)
    extra = _force(s, b, offset)
    available = np.maximum(0., s.loads[0]-5.)
    demand = 105.*s.world_velocity[0, :2]
    baseline = np.zeros((4, 3))
    baseline[:, :2] = available[:, None]*demand / max(available.sum(), 4.*np.linalg.norm(demand))
    prior = np.zeros_like(baseline)
    prior[3, 2] = -.648*reserve
    joints = s.q[0, LEG_ORDER].reshape(4, 3)
    old = _reaction_torque(joints, s.rot[0].apply(baseline))/b.kp
    old *= .06/np.maximum(.06, abs(old).max(axis=1, keepdims=True))
    old += _reaction_torque(joints, s.rot[0].apply(prior))/b.kp
    assert np.max(abs(offset)) <= .03 + 1.e-12
    assert np.max(abs(old+offset)) <= .06 + 1.e-12
    assert np.all(np.linalg.norm((baseline+extra)[:, :2], axis=1) <= .25*available + 1.e-12)
    assert np.all(abs((prior+extra)[:, 2]) <= .5*available + 1.e-12)
    np.testing.assert_allclose(np.cross(s.feet[0]-s.pos[0], extra).sum(axis=0), 0., atol=1.e-12)
    if speed >= .55:
        np.testing.assert_allclose(offset, 0., atol=1.e-12)
