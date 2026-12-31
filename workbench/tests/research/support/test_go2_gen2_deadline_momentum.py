"""No simulator. The only action under test is a bounded CTS command change."""
from copy import deepcopy
import json
from types import SimpleNamespace

import numpy as np
import pytest

from workbench.research.support import go2_gen2_deadline_momentum as m


FORWARD = np.array([.8, 0., -.8])
STOP = np.zeros(3)


def sample(load=(70., 65., 60., 0.), *, reach=.11, speed=.8):
    return SimpleNamespace(
        feet=np.array([[[reach, .13, .022], [reach, -.13, .022],
                        [-.2, .13, .022], [-.2, -.13, .022]]]),
        loads=np.array([load], dtype=float),
        pos=np.array([[0., 0., .3]]), rpy=np.zeros((1, 3)),
        world_velocity=np.array([[speed, 0., 0.]]))


def warm(s):
    brake = m.MomentumBrake()
    assert brake.step(9, -1, FORWARD, FORWARD, s, FORWARD) is FORWARD
    return brake


def test_changes_only_the_scheduled_forward_component():
    s = sample()
    control = warm(s)
    first = control.step(10, 0, FORWARD, STOP, s, FORWARD)
    np.testing.assert_allclose(first, [.7, 0., -.8])
    np.testing.assert_array_equal(FORWARD, [.8, 0., -.8])
    assert control.step(11, 1, FORWARD, STOP, s, FORWARD) is FORWARD
    reduced = control.step(12, 2, FORWARD, STOP, s, FORWARD*.25)
    np.testing.assert_allclose(reduced, [.15, 0., -.2])
    record = m.activity(control.export())
    assert record["first"] == 10 and record["tick"] == [10, 12]
    assert record["age"] == [0, 2] and record["samples"] == 3


@pytest.mark.parametrize("age,external,last", [
    (-1, FORWARD, FORWARD), (24, STOP, FORWARD), (27, STOP, FORWARD),
    (5, FORWARD, FORWARD), (4, np.array([0., .35, 0.]), FORWARD),
    (0, STOP, -FORWARD), (0, STOP, np.array([.8, 0., 0.])),
    (0, STOP, np.array([.8, .35, -.8])), (0, STOP, np.array([0., 0., .8])),
    (0, STOP, STOP)])
def test_other_motion_and_reentry_are_bitwise_unchanged(age, external, last):
    s = sample()
    control = warm(s)
    assert control.step(10, age, last, external, s, last) is last
    assert control.export()["gen2_momentum"].shape == (0, m.WIDTH)


@pytest.mark.parametrize("load", [(0, 70, 60, 60), (70, 5, 40, 40), (70, 80, 5, 0),
                                  (135, 25, 25, 0), (30, 130, 0, 30)])
def test_no_new_drop_without_bearing_tripod(load):
    s = sample(load)
    assert warm(s).step(10, 0, FORWARD, STOP, s, FORWARD) is FORWARD


def test_needs_the_same_diagonal_on_two_successive_sensor_ticks():
    old, new = sample(), sample((70., 65., 0., 60.))
    for k in (10, 12):
        control = warm(old)
        assert control.step(k, 0, FORWARD, STOP, new, FORWARD) is FORWARD
        control.step(k+1, 1, FORWARD, STOP, new, FORWARD)
        assert control.step(k+2, 2, FORWARD, STOP, new, FORWARD)[0] < .8


def test_lost_contact_can_neither_accumulate_a_drop_nor_reaccelerate():
    s = sample()
    control = warm(s)
    first = control.step(10, 0, FORWARD, STOP, s, FORWARD)
    airborne = sample((70., 0., 0., 40.))
    control.step(11, 1, FORWARD, STOP, airborne, FORWARD)
    capped = control.step(12, 2, FORWARD, STOP, airborne, FORWARD)
    np.testing.assert_array_equal(capped, first)
    for k in range(13, 34):
        nominal = FORWARD*((34-k)/22)**4.5
        assert control.step(k, k-10, FORWARD, STOP, airborne, nominal) is nominal
    log = control.export()["gen2_momentum"]
    assert np.all(np.diff(log[:, 17]) <= 0.)
    assert m.activity(control.export())["capped_after_support_loss"] == 1
    assert control.step(34, 24, FORWARD, STOP, s, STOP) is STOP


def test_yaw_reflection_and_translation_preserve_the_decision():
    left = sample(reach=.17)
    left.feet[0, 0, 0] -= .045
    left.world_velocity[0, 1] = .11
    right = deepcopy(left)
    right.feet = right.feet[:, [1, 0, 3, 2]]*[1., -1., 1.]
    right.loads = right.loads[:, [1, 0, 3, 2]]
    right.world_velocity *= [1., -1., 1.]
    angle = .86
    rot = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    right.pos += [2., -2., .01]
    right.feet[:, :, :2] = right.feet[:, :, :2] @ rot
    right.feet += [2., -2., .01]
    right.rpy[0, 2] = angle
    right.world_velocity[:, :2] = right.world_velocity[:, :2] @ rot
    np.testing.assert_allclose(m._preview(left), m._preview(right), atol=1.e-12)
    rightward = FORWARD*[1., 1., -1.]
    a = warm(left).step(10, 0, FORWARD, STOP, left, FORWARD)
    b = warm(right).step(10, 0, rightward, STOP, right, rightward)
    assert 0 < a[0] < .8
    np.testing.assert_allclose(a, b*[1., 1., -1.])


def test_large_margin_wrong_velocity_and_bad_geometry_cannot_trigger():
    crossed = sample()
    crossed.feet[0, 0, 1] = -.04
    for s in (sample(reach=.30), sample(speed=-.1), sample(speed=.01), crossed):
        assert warm(s).step(10, 0, FORWARD, STOP, s, FORWARD) is FORWARD


def archive(reach=.11):
    s = sample(reach=reach)
    count, release = 34, 5
    rows, inputs = np.zeros((count+1, 59)), np.zeros((count, 39))
    rows[:, 0] = np.arange(count+1)
    rows[:, 1:4] = s.pos
    rows[:, 10:14] = s.loads
    rows[:, 14:17] = s.world_velocity
    rows[:, 44:56] = s.feet.ravel()
    rows[:release, 56:] = FORWARD
    feedback = np.column_stack([rows[:-1, 56:], np.deg2rad(rows[:-1, 4:7]),
                                rows[:-1, 14:20], rows[:-1, 10:14], rows[:-1, 20:56]])
    age = np.arange(count)-release
    inputs[:, :3] = FORWARD*np.clip(1.-age/24., 0., 1.)[:, None]
    phase = np.array(["walk"]*release+["decel"]*24+["transfer"]*5)
    dispatch = np.column_stack([np.arange(count), np.maximum(age, -1),
                                (np.arange(count) % 2 == 0), inputs[:, :3]])
    return dict(rows=rows, trace=inputs, robust_feedback=feedback, robust_phase=phase,
                robust_targets=np.zeros((count, 50)), write=np.zeros((count, 19)),
                gen2_dispatch=dispatch, rl_checkpoint="test", case=json.dumps(
                    dict(robust=dict(path="a", sha256="test"), scene="same")))


def replay(baseline):
    trial = deepcopy(baseline)
    trial.update(m.shadow(baseline))
    for row in trial["gen2_momentum"]:
        trial["trace"][int(row[0]), :3] = row[m.AFTER]
        trial["gen2_dispatch"][int(row[0]), 3:] = row[m.AFTER]
    return trial


def test_prefix_ends_before_first_modified_cts_write_and_checks_state_through_it():
    baseline = archive()
    trial = replay(baseline)
    trial["write"][6, 7] = .1
    assert m.compare_prefix(baseline, trial) == 6
    trial["write"][5, 7] = .1
    with pytest.raises(AssertionError):
        m.compare_prefix(baseline, trial)
    trial = replay(baseline)
    trial["rows"][6, 20] += .001
    with pytest.raises(AssertionError):
        m.compare_prefix(baseline, trial)


def test_inactive_control_checks_complete_trajectory_and_forbids_mixed_arms():
    baseline = archive(.30)
    trial = replay(baseline)
    assert m.compare_prefix(baseline, trial) == -1
    trial["rows"][-1, 20] += .001
    with pytest.raises(AssertionError):
        m.compare_prefix(baseline, trial)
    with pytest.raises(ValueError, match="baseline"):
        m.shadow(dict(baseline, gen2_fore_support=np.empty((0, 20))))


@pytest.mark.parametrize("key", ["command", "load", "first", "age", "dispatch",
                                  "actor", "policy", "sensor", "missing"])
def test_unverified_input_or_edit_fails_closed(key):
    source = archive()
    trial = replay(source)
    if key == "command":
        trial["trace"][6, 2] += .1
    elif key == "load":
        trial["gen2_momentum"][2, 18] -= 1.
    elif key == "first":
        trial["gen2_momentum_first"] += 1
    elif key == "age":
        trial["gen2_momentum"][1, 1] += 1.
    elif key == "dispatch":
        trial["gen2_dispatch"][6, 3] += .1
    elif key == "actor":
        trial["rl_checkpoint"] = "other"
    elif key == "policy":
        trial["robust_targets"][6, 2] += .1
    elif key == "sensor":
        trial["robust_feedback"][7, 12] -= 1.
    else:
        trial["gen2_momentum"] = trial["gen2_momentum"][:-1]
    with pytest.raises((AssertionError, ValueError)):
        m.compare_prefix(source, trial)


def test_overlay_is_exclusive_and_attaches_before_dispatch():
    code = b"""def run():
    source, timing, knees, elapsed, motor = [], [], [], [], []
    if a:
        if b:
            if c:
                actual=last*finish.ramp_factor(age)
            if restart_mode:
                dispatch.append(actual)
    if replay:
        evidence.update(replay.finish())
"""
    patched = m.overlay(code)
    assert patched.index(b"momentum.step") < patched.index(b"dispatch.append")
    assert b"actual=last*finish.ramp_factor(age)" in patched
    for other in (patched, b"# ForwardBrakeSupport\n"+code, code.replace(b"actual", b"other")):
        with pytest.raises(ValueError):
            m.overlay(other)
