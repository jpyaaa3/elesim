"""Bounded horizontal damping from measured settling into a four-foot hold."""
import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from elesim_sim.robot.go2.home_gait.equations import LEG_ORDER
from workbench.research.analysis import go2_gen2_landing_replay as replay
from workbench.research.analysis.go2_gen2_stand_trim import brake as replay_brake
from workbench.research.experiments.go2_gen2_loaded_gait import (
    prepare_forward_release, transfer_class,
)
from workbench.research.experiments.go2_gen2_loaded_release import hold_damping
from workbench.research.experiments.go2_repair_finish import _reaction_torque
from workbench.tests.research.experiments.test_go2_gen2_bound308 import BOUND
from workbench.tests.research.experiments.test_go2_gen2_trunk_reserve import BASE, RESERVE
from workbench.tests.research.experiments.test_go2_repair_finish import setup_brake


DAMP = dict(RESERVE, gen2_hold_damping=True)


def _holding():
    s, b = setup_brake()
    b.age, b.trunk_return = 110, 78
    b.hold, b.phase, b.done = True, "hold", [2, 1, 3, 0]
    s.world_velocity[0] = [.012, -.009, .03]
    return s, b, b.stand.ravel().copy()


@pytest.mark.parametrize("yaw", [-2.6, 0., 1.3])
@pytest.mark.parametrize("speed", [.015, .6])
def test_ground_reaction_damps_horizontal_motion_with_per_foot_load_limits(yaw, speed):
    s, b, goal = _holding()
    s.rot = Rotation.from_euler("xyz", [[.07, -.11, yaw]]).inv()
    direction = np.array([-.6, .8, 0.])
    s.world_velocity[0] = speed*direction + [0., 0., .1]
    s.loads[0] = [6., 34., 55., 25.]
    spare = s.loads[0] - 5.
    captured = []

    def reaction(joints, force):
        np.testing.assert_array_equal(joints, s.q[0, LEG_ORDER].reshape(4, 3))
        captured.append(s.rot[0].inv().apply(force))
        return _reaction_torque(joints, force)

    before = goal.copy()
    result = hold_damping(b, s, goal, reaction, LEG_ORDER)
    np.testing.assert_array_equal(goal, before)
    force, = captured
    expected = 105.*speed if speed == .015 else .25*spare.sum()
    np.testing.assert_allclose(force.sum(axis=0), expected*direction, atol=1.e-12)
    np.testing.assert_allclose(force, spare[:, None]/spare.sum()*expected*direction, atol=1.e-12)
    assert np.all(np.linalg.norm(force, axis=1) <= .25*spare + 1.e-12)
    assert 0. < np.max(abs(result-goal)) <= .005 + 1.e-12


def test_joint_bound_scales_each_leg_independently():
    s, b, goal = _holding()
    requested = np.array([[.012, -.004, .003], [-.002, .001, .004],
                          [.002, -.020, 0.], [0., 0., -.005]])
    result = hold_damping(b, s, goal, lambda q, f: b.kp*requested, LEG_ORDER)
    expected = requested*np.array([5./12., 1., .25, 1.])[:, None]
    np.testing.assert_allclose((result-goal).reshape(4, 3), expected, atol=1.e-12)


@pytest.mark.parametrize("gate", ["no_goal", "swing", "settle", "fault", "unguarded",
                                  "no_return", "vertical", "tiny", 0, 1, 2, 3])
def test_never_writes_unsupported_or_inactive_goals(gate):
    s, b, goal = _holding()
    if gate == "no_goal":
        goal = None
    elif gate == "swing":
        b.done.pop()
    elif gate == "settle":
        b.hold = False
    elif gate == "fault":
        b.fault = "unloaded_stand"
    elif gate == "unguarded":
        b.guarded = False
    elif gate == "no_return":
        del b.trunk_return
    elif gate in ("tiny", "vertical"):
        s.world_velocity[0, :2] = [1.e-8 if gate == "tiny" else 0., 0.]
    else:
        s.loads[0, gate] = 5.
    assert hold_damping(b, s, goal, None, LEG_ORDER) is goal
    assert b.age == 110
    if gate in ("no_goal", "swing", "settle", "fault", "unguarded", "no_return"):
        assert not hasattr(b, "hold_begin")


def test_a_quiet_first_sample_does_not_restart_the_fade_on_later_motion():
    s, b, goal = _holding()
    original = s.world_velocity.copy()
    s.world_velocity.fill(0.)
    assert hold_damping(b, s, goal, None, LEG_ORDER) is goal
    s.world_velocity[:] = original
    for elapsed in range(1, 36):
        b.age = 110 + elapsed
        adjusted = hold_damping(b, s, goal, _reaction_torque, LEG_ORDER)
        assert b.hold_begin == 110 and b.age == 110 + elapsed
        if elapsed == 1:
            initial = adjusted - goal
            assert 0. < np.max(abs(initial)) < .005
        t = np.clip((elapsed-24)/8., 0., 1.)
        np.testing.assert_allclose(adjusted-goal, initial*(1.-3.*t**2+2.*t**3), atol=1.e-12)
        if elapsed >= 32:
            assert adjusted is goal


def _terminal(profile, moving, returned=True):
    s, original = setup_brake()
    cls = transfer_class(dict(BOUND, **replay.OPTIONS, **profile))
    record = replay.inputs({"case": json.dumps(BOUND)}, profile=profile)
    b = replay_brake(json.loads(record["case"]), original.ref, original.stand, np.array([.8, 0., .8]))
    assert type(b) is cls
    prepare_forward_release(b, s, 425)
    b._begin(s, np.zeros(12))
    b.done, b.age = [2, 1, 3, 0], 68
    if returned:
        b.trunk_reserve, b.trunk_return = np.array([.015, 0.]), 38
    if moving:
        s.world_velocity[0, :2] = [.012, -.009]
    return s, b


def test_real_transfer_preserves_settle_damping_without_delaying_hold_or_faults():
    s, b = _terminal(DAMP, True)
    stationary, reference = _terminal(DAMP, False)
    _, prior = _terminal(RESERVE, True)
    assert type(prior) is not type(b)
    tau = np.zeros(12)
    settle = b.command(s, tau)
    np.testing.assert_array_equal(settle, prior.command(s, tau))
    delta = settle - reference.command(stationary, tau)
    assert 0. < np.max(abs(delta)) < .005
    assert b.age == 69 and not b.hold and not hasattr(b, "hold_begin")
    for tick in range(3):
        old = prior.command(s, tau)
        new = b.command(s, tau)
        assert prior.hold and b.hold and prior.age == b.age == 70 + tick
        assert b.hold_begin == 70 and not hasattr(prior, "hold_begin")
        np.testing.assert_array_equal(old, prior.stand.ravel())
        np.testing.assert_allclose(new-old, delta, atol=1.e-12)
    s.loads[0, 3] = 5.
    np.testing.assert_array_equal(b.command(s, tau), prior.command(s, tau))
    assert b.fault == prior.fault == "unloaded_stand"


def test_an_ordinary_unreserved_hold_is_unchanged():
    s, b = _terminal(DAMP, True, returned=False)
    _, prior = _terminal(RESERVE, True, returned=False)
    for _ in range(36):
        np.testing.assert_array_equal(b.command(s, np.zeros(12)), prior.command(s, np.zeros(12)))
    assert b.hold and not hasattr(b, "hold_begin")


@pytest.mark.parametrize("bad", [
    dict(BASE, gen2_hold_damping=True), dict(RESERVE, gen2_hold_damping=1),
    dict(RESERVE, gen2_hold_damping=False), dict(DAMP, gen2_fore_reserve=True),
    dict(DAMP, gen2_brake_lead=2), dict(DAMP, gen2_floor_reach=True),
])
def test_damping_requires_an_explicit_standalone_trunk_profile(bad):
    with pytest.raises(ValueError):
        transfer_class(dict(BOUND, **replay.OPTIONS, **bad))
    with pytest.raises(ValueError):
        replay.inputs({"case": "{}"}, profile=bad)


def test_trial_metadata_cannot_enable_unrequested_hold_damping():
    with pytest.raises(ValueError, match="unrequested"):
        replay.inputs({"case": json.dumps(DAMP)}, profile=RESERVE)
